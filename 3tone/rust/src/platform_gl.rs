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
use crate::ga::Motor;
use crate::material::{resolve_material_bindings, MaterialBindings, MaterialDesc, MaterialValue};
use crate::particles::ParticleInstance;
use crate::render::{
    fill_particle_instance_attributes, identity, motor_to_palette_matrix, normalize_direction,
    pack_skin_attributes, skinned_max_joint_used, update_skinned_mesh_vertex_buffers,
    validate_particle_batch_capacity, validate_skinned_mesh, ColorGradeError, ColorGradeSettings,
    DrawCommand, Mat4, Material, PbrTextureSlots, RenderLighting, Renderer, ToneMapOperator,
    MAX_RENDER_POINT_LIGHTS, PARTICLE_INSTANCE_ATTR_FLOATS, SKIN_ATTRIBUTE_BLOCKS,
    SKIN_ATTRIBUTE_BLOCK_FLOATS,
};
use crate::resource::ResourceHandle;
use crate::shader::{
    particle_billboard_instanced_shader, particle_billboard_instanced_shader_330,
    standard_material_shader, standard_material_shader_lit, standard_material_shader_pbr_lit,
    standard_material_shader_pbr_skinned_dq_lit, standard_material_shader_pbr_skinned_lit,
    standard_material_shader_skinned_dq_lit, standard_material_shader_skinned_lit, ShaderCacheKey,
    ShaderProgram, SkinnedShaderGlslVersion, SKINNED_MAX_JOINTS,
};
use crate::skinning::SkinWeights;
use crate::ui_core::{ClipRect, Color, UiBatch, UiDrawList, UiShader, UiVertex};

const GL_COLOR_BUFFER_BIT: u32 = 0x0000_4000;
const GL_DEPTH_BUFFER_BIT: u32 = 0x0000_0100;
const GL_DEPTH_TEST: u32 = 0x0B71;
const GL_CULL_FACE: u32 = 0x0B44;
const GL_BLEND: u32 = 0x0BE2;
const GL_SCISSOR_TEST: u32 = 0x0C11;
const GL_ONE: u32 = 1;
const GL_SRC_ALPHA: u32 = 0x0302;
const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
const GL_MODELVIEW: u32 = 0x1700;
const GL_PROJECTION: u32 = 0x1701;
const GL_TRIANGLES: u32 = 0x0004;
const GL_NO_ERROR: u32 = 0;
const GL_TEXTURE_2D: u32 = 0x0DE1;
const GL_TEXTURE0: u32 = 0x84C0;
const GL_TEXTURE1: u32 = 0x84C1;
const GL_TEXTURE2: u32 = 0x84C2;
const GL_TEXTURE3: u32 = 0x84C3;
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
const GL_ARRAY_BUFFER: u32 = 0x8892;
const GL_STATIC_DRAW: u32 = 0x88E4;
const GL_DYNAMIC_DRAW: u32 = 0x88E8;
const GL_MAX_VERTEX_UNIFORM_COMPONENTS: u32 = 0x8B4A;
const GL_VENDOR: u32 = 0x1F00;
const GL_RENDERER: u32 = 0x1F01;
const GL_VERSION: u32 = 0x1F02;
const GL_SHADING_LANGUAGE_VERSION: u32 = 0x8B8C;
/// Vertex uniform components reserved for matrices, material, light, and sampler state
/// on top of the skinning matrix palette.
const SKINNED_UNIFORM_RESERVED_COMPONENTS: usize = 64;
/// Default directional light direction: `normalize([1, 1, 1])`.
const DEFAULT_LIGHT_DIR: [f32; 3] = [0.577_350_3, 0.577_350_3, 0.577_350_3];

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
    fn glGetIntegerv(pname: u32, data: *mut c_int);
    fn glGetString(name: u32) -> *const u8;
    fn glViewport(x: c_int, y: c_int, width: c_int, height: c_int);
    fn glScissor(x: c_int, y: c_int, width: c_int, height: c_int);
    fn glBlendFunc(source: u32, destination: u32);
    fn glDepthMask(flag: u8);
    fn glDrawElements(mode: u32, count: c_int, element_type: u32, indices: *const c_void);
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
    fn glGetIntegerv(pname: u32, data: *mut c_int);
    fn glGetString(name: u32) -> *const u8;
    fn glViewport(x: c_int, y: c_int, width: c_int, height: c_int);
    fn glScissor(x: c_int, y: c_int, width: c_int, height: c_int);
    fn glBlendFunc(source: u32, destination: u32);
    fn glDepthMask(flag: u8);
    fn glDrawElements(mode: u32, count: c_int, element_type: u32, indices: *const c_void);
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

/// Query a core OpenGL 1.1 info string (`GL_VENDOR`, `GL_RENDERER`, `GL_VERSION`, ...).
///
/// Returns `"Р В Р вЂ¦Р В Р’ВµР В РўвЂР В РЎвЂўР РЋР С“Р РЋРІР‚С™Р РЋРЎвЂњР В РЎвЂ”Р В Р вЂ¦Р В РЎвЂў"` when the driver returns a null pointer (for example when no
/// context is current or the enum is unsupported by a legacy driver).
fn gl_string(name: u32) -> String {
    // SAFETY: `glGetString` returns a NUL-terminated UTF-8/ASCII string owned by the
    // driver for the lifetime of the current context; it is copied immediately.
    unsafe {
        let pointer = glGetString(name);
        if pointer.is_null() {
            return "unavailable".to_string();
        }
        std::ffi::CStr::from_ptr(pointer.cast::<c_char>())
            .to_string_lossy()
            .into_owned()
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
    active_texture: unsafe extern "system" fn(u32),
    get_uniform_location: unsafe extern "system" fn(u32, *const c_char) -> c_int,
    get_attrib_location: unsafe extern "system" fn(u32, *const c_char) -> c_int,
    uniform_matrix_4fv: unsafe extern "system" fn(c_int, c_int, u8, *const f32),
    uniform_4f: unsafe extern "system" fn(c_int, f32, f32, f32, f32),
    uniform_3f: unsafe extern "system" fn(c_int, f32, f32, f32),
    uniform_4fv: unsafe extern "system" fn(c_int, c_int, *const f32),
    uniform_2f: unsafe extern "system" fn(c_int, f32, f32),
    uniform_1f: unsafe extern "system" fn(c_int, f32),
    uniform_1i: unsafe extern "system" fn(c_int, c_int),
    vertex_attrib_pointer: unsafe extern "system" fn(u32, c_int, u32, u8, c_int, *const c_void),
    enable_vertex_attrib_array: unsafe extern "system" fn(u32),
    disable_vertex_attrib_array: unsafe extern "system" fn(u32),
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
            active_texture: load_proc!("glActiveTexture", unsafe extern "system" fn(u32)),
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
            uniform_4fv: load_proc!(
                "glUniform4fv",
                unsafe extern "system" fn(c_int, c_int, *const f32)
            ),
            uniform_2f: load_proc!("glUniform2f", unsafe extern "system" fn(c_int, f32, f32)),
            uniform_1f: load_proc!("glUniform1f", unsafe extern "system" fn(c_int, f32)),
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
    u_point_pos: c_int,
    u_point_color: c_int,
    u_point_light_count: c_int,
    u_metallic: c_int,
    u_roughness: c_int,
    u_emissive: c_int,
    u_metallic_roughness_map: c_int,
    u_emissive_map: c_int,
    u_occlusion_map: c_int,
    u_has_mr_map: c_int,
    u_has_emissive_map: c_int,
    u_has_occlusion_map: c_int,
    u_grade_enabled: c_int,
    u_exposure_ev: c_int,
    u_tone_map: c_int,
    u_gamma: c_int,
    u_contrast: c_int,
    u_saturation: c_int,
    u_temperature: c_int,
    u_tint: c_int,
    u_vignette: c_int,
    u_viewport: c_int,
    a_position: c_int,
    a_uv: c_int,
    a_normal: c_int,
    u_bone: c_int,
    u_bone_real: c_int,
    u_bone_dual: c_int,
    a_joints: c_int,
    a_weights: c_int,
    a_joints2: c_int,
    a_weights2: c_int,
}

/// Compiled standard material programs and the entry points that operate on them.
///
/// Lit variants are best-effort: a compilation or link failure leaves the corresponding
/// `Option` as `None` so drawing falls back to the base program (or fixed-function
/// rendering when the base shader state itself is unavailable). Skinned lit programs are
/// loaded only when the context advertises enough vertex uniform components for the
/// 64-joint palette; otherwise `skinned_error` records a typed reason surfaced by
/// `DrawSkinned`.
#[derive(Clone, Copy)]
struct GlParticleShaderProgram {
    program: u32,
    u_projection: c_int,
    u_view: c_int,
    u_model: c_int,
    u_albedo: c_int,
    u_texture: c_int,
    u_use_texture: c_int,
    a_center: c_int,
    a_corner: c_int,
    a_color: c_int,
    a_params: c_int,
}

#[derive(Clone, Copy)]
struct GlPlanarReflectionProgram {
    program: u32,
    u_projection: c_int,
    u_view: c_int,
    u_model: c_int,
    u_reflection_vp: c_int,
    u_reflection_texture: c_int,
    u_albedo: c_int,
    u_tint: c_int,
    u_clip_plane: c_int,
    u_params: c_int,
    a_position: c_int,
    a_uv: c_int,
    a_normal: c_int,
}

struct ShaderState {
    api: ShaderApi,
    untextured: GlShaderProgram,
    textured: GlShaderProgram,
    lit_untextured: Option<GlShaderProgram>,
    lit_textured: Option<GlShaderProgram>,
    pbr_untextured: Option<GlShaderProgram>,
    pbr_textured: Option<GlShaderProgram>,
    pbr_error: Option<String>,
    skinned_untextured: Option<GlShaderProgram>,
    skinned_textured: Option<GlShaderProgram>,
    skinned_error: Option<String>,
    skinned_dq_untextured: Option<GlShaderProgram>,
    skinned_dq_textured: Option<GlShaderProgram>,
    skinned_dq_error: Option<String>,
    pbr_skinned_untextured: Option<GlShaderProgram>,
    pbr_skinned_textured: Option<GlShaderProgram>,
    pbr_skinned_error: Option<String>,
    pbr_skinned_dq_untextured: Option<GlShaderProgram>,
    pbr_skinned_dq_textured: Option<GlShaderProgram>,
    pbr_skinned_dq_error: Option<String>,
    particle_untextured: Option<GlParticleShaderProgram>,
    particle_textured: Option<GlParticleShaderProgram>,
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

fn build_particle_shader_program_report(
    api: &ShaderApi,
    source: &ShaderProgram,
    textured: bool,
) -> Result<GlParticleShaderProgram, String> {
    let vertex = compile_shader_stage_report(api, GL_VERTEX_SHADER, &source.vertex)?;
    let fragment = match compile_shader_stage_report(api, GL_FRAGMENT_SHADER, &source.fragment) {
        Ok(fragment) => fragment,
        Err(error) => {
            unsafe {
                (api.delete_shader)(vertex);
            }
            return Err(error);
        }
    };
    unsafe {
        let program = (api.create_program)();
        if program == 0 {
            (api.delete_shader)(vertex);
            (api.delete_shader)(fragment);
            return Err("glCreateProgram returned 0".into());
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
                format!("GLSL program '{}' link failed", source.name)
            } else {
                format!("GLSL program '{}' link failed: {message}", source.name)
            });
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
        let a_center = (api.get_attrib_location)(program, b"a_center\0".as_ptr().cast());
        let a_corner = (api.get_attrib_location)(program, b"a_corner\0".as_ptr().cast());
        let a_color = (api.get_attrib_location)(program, b"a_color\0".as_ptr().cast());
        let a_params = (api.get_attrib_location)(program, b"a_params\0".as_ptr().cast());
        let valid = u_projection >= 0
            && u_view >= 0
            && u_model >= 0
            && u_albedo >= 0
            && a_center >= 0
            && a_corner >= 0
            && a_color >= 0
            && a_params >= 0
            && (!textured || (u_texture >= 0 && u_use_texture >= 0));
        if !valid {
            (api.delete_program)(program);
            return Err(format!(
                "GLSL program '{}' is missing required uniforms or attributes",
                source.name
            ));
        }
        Ok(GlParticleShaderProgram {
            program,
            u_projection,
            u_view,
            u_model,
            u_albedo,
            u_texture,
            u_use_texture,
            a_center,
            a_corner,
            a_color,
            a_params,
        })
    }
}

fn build_planar_reflection_program_report(
    api: &ShaderApi,
) -> Result<GlPlanarReflectionProgram, String> {
    let source = crate::shader::planar_reflection_shader();
    let vertex = compile_shader_stage_report(api, GL_VERTEX_SHADER, &source.vertex)?;
    let fragment = match compile_shader_stage_report(api, GL_FRAGMENT_SHADER, &source.fragment) {
        Ok(fragment) => fragment,
        Err(error) => {
            unsafe {
                (api.delete_shader)(vertex);
            }
            return Err(error);
        }
    };
    unsafe {
        let program = (api.create_program)();
        if program == 0 {
            (api.delete_shader)(vertex);
            (api.delete_shader)(fragment);
            return Err("glCreateProgram returned 0".into());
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
                "GLSL program 'planar_reflection' link failed".into()
            } else {
                format!("GLSL program 'planar_reflection' link failed: {message}")
            });
        }
        let get_u = |name: &[u8]| (api.get_uniform_location)(program, name.as_ptr().cast());
        let get_a = |name: &[u8]| (api.get_attrib_location)(program, name.as_ptr().cast());
        let u_projection = get_u(b"u_projection\0");
        let u_view = get_u(b"u_view\0");
        let u_model = get_u(b"u_model\0");
        let u_reflection_vp = get_u(b"u_reflection_vp\0");
        let u_reflection_texture = get_u(b"u_reflection_texture\0");
        let u_albedo = get_u(b"u_albedo\0");
        let u_tint = get_u(b"u_tint\0");
        let u_clip_plane = get_u(b"u_clip_plane\0");
        let u_params = get_u(b"u_params\0");
        let a_position = get_a(b"a_position\0");
        let a_uv = get_a(b"a_uv\0");
        let a_normal = get_a(b"a_normal\0");
        let valid = u_projection >= 0
            && u_view >= 0
            && u_model >= 0
            && u_reflection_vp >= 0
            && u_reflection_texture >= 0
            && u_albedo >= 0
            && u_tint >= 0
            && u_clip_plane >= 0
            && u_params >= 0
            && a_position >= 0
            && a_uv >= 0
            && a_normal >= 0;
        if !valid {
            (api.delete_program)(program);
            return Err(
                "GLSL program 'planar_reflection' is missing required uniforms or attributes"
                    .into(),
            );
        }
        Ok(GlPlanarReflectionProgram {
            program,
            u_projection,
            u_view,
            u_model,
            u_reflection_vp,
            u_reflection_texture,
            u_albedo,
            u_tint,
            u_clip_plane,
            u_params,
            a_position,
            a_uv,
            a_normal,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ShadingMode {
    Unlit,
    Lit,
    Pbr,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SkinningMode {
    None,
    Matrix,
    DualQuaternion,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ShaderVariantFlags {
    textured: bool,
    shading: ShadingMode,
    skinning: SkinningMode,
}

fn build_shader_program_report(
    api: &ShaderApi,
    source: &ShaderProgram,
    textured: bool,
    lit: bool,
    skinned: bool,
) -> Result<GlShaderProgram, String> {
    let flags = ShaderVariantFlags {
        textured,
        shading: if lit {
            ShadingMode::Lit
        } else {
            ShadingMode::Unlit
        },
        skinning: if skinned {
            SkinningMode::Matrix
        } else {
            SkinningMode::None
        },
    };
    build_shader_program_report_inner(api, source, flags)
}

fn build_pbr_shader_program_report(
    api: &ShaderApi,
    source: &ShaderProgram,
    textured: bool,
) -> Result<GlShaderProgram, String> {
    let flags = ShaderVariantFlags {
        textured,
        shading: ShadingMode::Pbr,
        skinning: SkinningMode::None,
    };
    build_shader_program_report_inner(api, source, flags)
}

fn build_shader_program_report_inner(
    api: &ShaderApi,
    source: &ShaderProgram,
    flags: ShaderVariantFlags,
) -> Result<GlShaderProgram, String> {
    let vertex = compile_shader_stage_report(api, GL_VERTEX_SHADER, &source.vertex)?;
    let fragment = match compile_shader_stage_report(api, GL_FRAGMENT_SHADER, &source.fragment) {
        Ok(fragment) => fragment,
        Err(error) => {
            // SAFETY: `vertex` was created in the current context and is deleted once.
            unsafe {
                (api.delete_shader)(vertex);
            }
            return Err(error);
        }
    };
    // SAFETY: shader objects were created in the current context; every created object is
    // deleted on both success and failure paths while the context is current.
    unsafe {
        let program = (api.create_program)();
        if program == 0 {
            (api.delete_shader)(vertex);
            (api.delete_shader)(fragment);
            return Err("glCreateProgram returned 0".into());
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
                format!("GLSL program '{}' link failed", source.name)
            } else {
                format!("GLSL program '{}' link failed: {message}", source.name)
            });
        }
        resolve_shader_locations(api, program, &source.name, flags)
    }
}

fn query_skinning_locations(
    api: &ShaderApi,
    program: u32,
    flags: ShaderVariantFlags,
) -> (c_int, c_int, c_int, c_int, c_int, c_int, c_int) {
    // SAFETY: `program` was linked in the current context; the queries neither mutate nor
    // delete GL objects and the name pointers are NUL-terminated literals.
    unsafe {
        let a_joints = (api.get_attrib_location)(program, b"a_joints\0".as_ptr().cast());
        let a_weights = (api.get_attrib_location)(program, b"a_weights\0".as_ptr().cast());
        let a_joints2 = (api.get_attrib_location)(program, b"a_joints2\0".as_ptr().cast());
        let a_weights2 = (api.get_attrib_location)(program, b"a_weights2\0".as_ptr().cast());
        match flags.skinning {
            SkinningMode::Matrix => (
                (api.get_uniform_location)(program, b"u_bone\0".as_ptr().cast()),
                -1,
                -1,
                a_joints,
                a_weights,
                a_joints2,
                a_weights2,
            ),
            SkinningMode::DualQuaternion => (
                -1,
                (api.get_uniform_location)(program, b"u_bone_real\0".as_ptr().cast()),
                (api.get_uniform_location)(program, b"u_bone_dual\0".as_ptr().cast()),
                a_joints,
                a_weights,
                a_joints2,
                a_weights2,
            ),
            SkinningMode::None => (-1, -1, -1, -1, -1, -1, -1),
        }
    }
}

/// Query the light uniforms and normal attribute shared by lit and PBR programs.
type LitLocationQuery = (c_int, c_int, c_int, c_int, c_int, c_int, c_int);

fn query_lit_locations(api: &ShaderApi, program: u32, shading: ShadingMode) -> LitLocationQuery {
    if matches!(shading, ShadingMode::Unlit) {
        return (-1, -1, -1, -1, -1, -1, -1);
    }
    // SAFETY: `program` was linked in the current context; the queries neither mutate nor
    // delete GL objects and the name pointers are NUL-terminated literals.
    unsafe {
        (
            (api.get_uniform_location)(program, b"u_light_dir\0".as_ptr().cast()),
            (api.get_uniform_location)(program, b"u_light_color\0".as_ptr().cast()),
            (api.get_uniform_location)(program, b"u_ambient\0".as_ptr().cast()),
            (api.get_uniform_location)(program, b"u_point_pos\0".as_ptr().cast()),
            (api.get_uniform_location)(program, b"u_point_color\0".as_ptr().cast()),
            (api.get_uniform_location)(program, b"u_point_light_count\0".as_ptr().cast()),
            (api.get_attrib_location)(program, b"a_normal\0".as_ptr().cast()),
        )
    }
}

/// Locations of the PBR surface parameters and optional texture-map uniforms.
#[derive(Clone, Copy)]
struct PbrUniformLocations {
    metallic: c_int,
    roughness: c_int,
    emissive: c_int,
    metallic_roughness_map: c_int,
    emissive_map: c_int,
    occlusion_map: c_int,
    has_mr_map: c_int,
    has_emissive_map: c_int,
    has_occlusion_map: c_int,
    grade_enabled: c_int,
    exposure_ev: c_int,
    tone_map: c_int,
    gamma: c_int,
    contrast: c_int,
    saturation: c_int,
    temperature: c_int,
    tint: c_int,
    vignette: c_int,
    viewport: c_int,
}

impl PbrUniformLocations {
    fn none() -> Self {
        Self {
            metallic: -1,
            roughness: -1,
            emissive: -1,
            metallic_roughness_map: -1,
            emissive_map: -1,
            occlusion_map: -1,
            has_mr_map: -1,
            has_emissive_map: -1,
            has_occlusion_map: -1,
            grade_enabled: -1,
            exposure_ev: -1,
            tone_map: -1,
            gamma: -1,
            contrast: -1,
            saturation: -1,
            temperature: -1,
            tint: -1,
            vignette: -1,
            viewport: -1,
        }
    }

    fn is_complete(self) -> bool {
        self.metallic >= 0
            && self.roughness >= 0
            && self.emissive >= 0
            && self.metallic_roughness_map >= 0
            && self.emissive_map >= 0
            && self.occlusion_map >= 0
            && self.has_mr_map >= 0
            && self.has_emissive_map >= 0
            && self.has_occlusion_map >= 0
            && self.grade_enabled >= 0
            && self.exposure_ev >= 0
            && self.tone_map >= 0
            && self.gamma >= 0
            && self.contrast >= 0
            && self.saturation >= 0
            && self.temperature >= 0
            && self.tint >= 0
            && self.vignette >= 0
            && self.viewport >= 0
    }
}

fn query_pbr_locations(api: &ShaderApi, program: u32, shading: ShadingMode) -> PbrUniformLocations {
    if !matches!(shading, ShadingMode::Pbr) {
        return PbrUniformLocations::none();
    }
    // SAFETY: `program` was linked in the current context; the name pointers are
    // NUL-terminated literals and the queries are read-only.
    unsafe {
        PbrUniformLocations {
            metallic: (api.get_uniform_location)(program, b"u_metallic\0".as_ptr().cast()),
            roughness: (api.get_uniform_location)(program, b"u_roughness\0".as_ptr().cast()),
            emissive: (api.get_uniform_location)(program, b"u_emissive\0".as_ptr().cast()),
            metallic_roughness_map: (api.get_uniform_location)(
                program,
                b"u_metallic_roughness_map\0".as_ptr().cast(),
            ),
            emissive_map: (api.get_uniform_location)(program, b"u_emissive_map\0".as_ptr().cast()),
            occlusion_map: (api.get_uniform_location)(
                program,
                b"u_occlusion_map\0".as_ptr().cast(),
            ),
            has_mr_map: (api.get_uniform_location)(program, b"u_has_mr_map\0".as_ptr().cast()),
            has_emissive_map: (api.get_uniform_location)(
                program,
                b"u_has_emissive_map\0".as_ptr().cast(),
            ),
            has_occlusion_map: (api.get_uniform_location)(
                program,
                b"u_has_occlusion_map\0".as_ptr().cast(),
            ),
            grade_enabled: (api.get_uniform_location)(
                program,
                b"u_grade_enabled\0".as_ptr().cast(),
            ),
            exposure_ev: (api.get_uniform_location)(program, b"u_exposure_ev\0".as_ptr().cast()),
            tone_map: (api.get_uniform_location)(program, b"u_tone_map\0".as_ptr().cast()),
            gamma: (api.get_uniform_location)(program, b"u_gamma\0".as_ptr().cast()),
            contrast: (api.get_uniform_location)(program, b"u_contrast\0".as_ptr().cast()),
            saturation: (api.get_uniform_location)(program, b"u_saturation\0".as_ptr().cast()),
            temperature: (api.get_uniform_location)(program, b"u_temperature\0".as_ptr().cast()),
            tint: (api.get_uniform_location)(program, b"u_tint\0".as_ptr().cast()),
            vignette: (api.get_uniform_location)(program, b"u_vignette\0".as_ptr().cast()),
            viewport: (api.get_uniform_location)(program, b"u_viewport\0".as_ptr().cast()),
        }
    }
}

/// Query the validated uniform and attribute locations of a linked program.
///
/// Deletes `program` and returns a typed error when any location required by the selected
/// shader variant is missing.
fn resolve_shader_locations(
    api: &ShaderApi,
    program: u32,
    source_name: &str,
    flags: ShaderVariantFlags,
) -> Result<GlShaderProgram, String> {
    // SAFETY: `program` was linked in the current context; the queries neither mutate nor
    // delete GL objects and the name pointers are NUL-terminated literals.
    unsafe {
        let u_projection = (api.get_uniform_location)(program, b"u_projection\0".as_ptr().cast());
        let u_view = (api.get_uniform_location)(program, b"u_view\0".as_ptr().cast());
        let u_model = (api.get_uniform_location)(program, b"u_model\0".as_ptr().cast());
        let u_albedo = (api.get_uniform_location)(program, b"u_albedo\0".as_ptr().cast());
        let (u_texture, u_use_texture) = if flags.textured {
            (
                (api.get_uniform_location)(program, b"u_texture\0".as_ptr().cast()),
                (api.get_uniform_location)(program, b"u_use_texture\0".as_ptr().cast()),
            )
        } else {
            (-1, -1)
        };
        let (
            u_light_dir,
            u_light_color,
            u_ambient,
            u_point_pos,
            u_point_color,
            u_point_light_count,
            a_normal,
        ) = query_lit_locations(api, program, flags.shading);
        let pbr = query_pbr_locations(api, program, flags.shading);
        let (u_bone, u_bone_real, u_bone_dual, a_joints, a_weights, a_joints2, a_weights2) =
            query_skinning_locations(api, program, flags);
        let a_position = (api.get_attrib_location)(program, b"a_position\0".as_ptr().cast());
        let a_uv = (api.get_attrib_location)(program, b"a_uv\0".as_ptr().cast());
        let skin_ok = a_joints >= 0 && a_weights >= 0 && a_joints2 >= 0 && a_weights2 >= 0;
        let valid = u_projection >= 0
            && u_view >= 0
            && u_model >= 0
            && u_albedo >= 0
            && a_position >= 0
            && (!flags.textured || (u_texture >= 0 && u_use_texture >= 0 && a_uv >= 0))
            && (matches!(flags.shading, ShadingMode::Unlit)
                || (u_light_dir >= 0
                    && u_light_color >= 0
                    && u_ambient >= 0
                    && u_point_pos >= 0
                    && u_point_color >= 0
                    && u_point_light_count >= 0
                    && a_normal >= 0))
            && (!matches!(flags.shading, ShadingMode::Pbr) || pbr.is_complete())
            && (matches!(
                flags.skinning,
                SkinningMode::None | SkinningMode::DualQuaternion
            ) || (u_bone >= 0 && skin_ok))
            && (!matches!(flags.skinning, SkinningMode::DualQuaternion)
                || (u_bone_real >= 0 && u_bone_dual >= 0 && skin_ok));
        if !valid {
            (api.delete_program)(program);
            return Err(format!(
                "GLSL program '{source_name}' is missing required uniforms or attributes"
            ));
        }
        Ok(GlShaderProgram {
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
            u_point_pos,
            u_point_color,
            u_point_light_count,
            u_metallic: pbr.metallic,
            u_roughness: pbr.roughness,
            u_emissive: pbr.emissive,
            u_metallic_roughness_map: pbr.metallic_roughness_map,
            u_emissive_map: pbr.emissive_map,
            u_occlusion_map: pbr.occlusion_map,
            u_has_mr_map: pbr.has_mr_map,
            u_has_emissive_map: pbr.has_emissive_map,
            u_has_occlusion_map: pbr.has_occlusion_map,
            u_grade_enabled: pbr.grade_enabled,
            u_exposure_ev: pbr.exposure_ev,
            u_tone_map: pbr.tone_map,
            u_gamma: pbr.gamma,
            u_contrast: pbr.contrast,
            u_saturation: pbr.saturation,
            u_temperature: pbr.temperature,
            u_tint: pbr.tint,
            u_vignette: pbr.vignette,
            u_viewport: pbr.viewport,
            a_position,
            a_uv,
            a_normal,
            u_bone,
            u_bone_real,
            u_bone_dual,
            a_joints,
            a_weights,
            a_joints2,
            a_weights2,
        })
    }
}

/// Maximum number of compiled custom shader programs kept in the renderer cache.
pub const MAX_CACHED_PROGRAMS: usize = 256;

/// Counters describing the custom shader program cache.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ShaderCacheStats {
    /// Cache lookups that reused an already compiled program.
    pub hits: u64,
    /// Cache lookups that required compiling a new program.
    pub misses: u64,
    /// Programs evicted to stay within [`MAX_CACHED_PROGRAMS`].
    pub evictions: u64,
    /// Programs currently held in the cache.
    pub live: usize,
}

/// Result of a successful [`GlRenderer::reload_custom_shader`] call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReloadOutcome {
    /// The supplied source is already active for this shader name; nothing changed.
    Unchanged,
    /// A different source was compiled and installed; the previous program was released.
    Reloaded,
}

/// A compiled custom shader program with uniform locations resolved from its reflection.
struct CustomShaderProgram {
    /// GL program handle.
    program: u32,
    /// Source name.
    name: String,
    /// Uniform name -> location; a missing name or a negative location means the
    /// uniform is not active in the program. Missing uniforms are cached as `-1`.
    uniform_locations: BTreeMap<String, c_int>,
}

/// A cached compiled custom program with its deterministic LRU timestamp.
struct CachedCustomProgram {
    program: CustomShaderProgram,
    last_used: u64,
}

/// Insertion plan computed before compiling a program so failed compiles do not mutate
/// cache state and capacity eviction is deterministic.
#[derive(Default)]
struct CustomCachePlan {
    /// Entry replaced by the incoming source when its program becomes unreferenced.
    replaced_key: Option<ShaderCacheKey>,
    /// Least-recently-used unreferenced entries to evict for capacity.
    evicted_keys: Vec<ShaderCacheKey>,
}

/// Pure cache and reference state for custom shader programs and materials.
///
/// This state machine never calls GL directly. Operations return the GL program
/// handles that must be deleted by the renderer, which keeps every deletion explicit
/// and makes the cache, eviction, reload, and drop cleanup testable without a GL
/// context.
struct CustomShaderState {
    limit: usize,
    entries: BTreeMap<ShaderCacheKey, CachedCustomProgram>,
    shader_names: BTreeMap<String, ShaderCacheKey>,
    material_names: BTreeMap<ResourceHandle, String>,
    stats: ShaderCacheStats,
    tick: u64,
}

impl CustomShaderState {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            entries: BTreeMap::new(),
            shader_names: BTreeMap::new(),
            material_names: BTreeMap::new(),
            stats: ShaderCacheStats::default(),
            tick: 0,
        }
    }

    fn stats(&self) -> ShaderCacheStats {
        let mut stats = self.stats;
        stats.live = self.entries.len();
        stats
    }

    fn contains_shader(&self, name: &str) -> bool {
        self.shader_names.contains_key(name)
    }

    fn shader_key(&self, name: &str) -> Option<ShaderCacheKey> {
        self.shader_names.get(name).copied()
    }

    fn refresh_live(&mut self) {
        self.stats.live = self.entries.len();
    }

    fn touch(&mut self, key: ShaderCacheKey) {
        self.tick = self.tick.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = self.tick;
        }
    }

    fn lookup(&mut self, key: ShaderCacheKey) -> bool {
        if self.entries.contains_key(&key) {
            self.stats.hits = self.stats.hits.saturating_add(1);
            self.touch(key);
            true
        } else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            false
        }
    }

    fn key_used_by_other_name(&self, key: ShaderCacheKey, excluded_name: Option<&str>) -> bool {
        self.shader_names.iter().any(|(name, mapped)| {
            *mapped == key && excluded_name.map_or(true, |excluded| name != excluded)
        })
    }

    fn plan_insertion(
        &self,
        incoming: ShaderCacheKey,
        replaced_name: Option<(&str, ShaderCacheKey)>,
    ) -> Result<CustomCachePlan, String> {
        if self.entries.contains_key(&incoming) {
            return Ok(CustomCachePlan::default());
        }
        if self.limit == 0 {
            return Err("custom shader program cache limit is zero".to_string());
        }
        let replaced_freed = match replaced_name {
            Some((name, old_key)) => !self.key_used_by_other_name(old_key, Some(name)),
            None => false,
        };
        let replaced_key = match (replaced_name, replaced_freed) {
            (Some((_, old_key)), true) => Some(old_key),
            _ => None,
        };
        let base_len = self
            .entries
            .len()
            .saturating_sub(usize::from(replaced_freed));
        let needed = (base_len + 1).saturating_sub(self.limit);
        let excluded_name = replaced_name.map(|(name, _)| name);
        let mut candidates: Vec<(u64, ShaderCacheKey)> = self
            .entries
            .iter()
            .filter(|(key, _)| {
                if replaced_key == Some(**key) {
                    return false;
                }
                !self.key_used_by_other_name(**key, excluded_name)
            })
            .map(|(key, entry)| (entry.last_used, *key))
            .collect();
        candidates.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
        if candidates.len() < needed {
            return Err(format!(
                "custom shader program cache is full: {needed} slot(s) required but no \
                 unreferenced programs can be evicted (limit {})",
                self.limit
            ));
        }
        Ok(CustomCachePlan {
            replaced_key,
            evicted_keys: candidates
                .into_iter()
                .take(needed)
                .map(|(_, key)| key)
                .collect(),
        })
    }

    fn register_program(
        &mut self,
        name: &str,
        key: ShaderCacheKey,
        program: CustomShaderProgram,
        plan: CustomCachePlan,
    ) -> Vec<u32> {
        let mut deletes = Vec::new();
        if let Some(replaced_key) = plan.replaced_key {
            if let Some(entry) = self.entries.remove(&replaced_key) {
                deletes.push(entry.program.program);
            }
        }
        for evicted_key in plan.evicted_keys {
            if let Some(entry) = self.entries.remove(&evicted_key) {
                self.stats.evictions = self.stats.evictions.saturating_add(1);
                deletes.push(entry.program.program);
            }
        }
        self.tick = self.tick.saturating_add(1);
        let last_used = self.tick;
        if let Some(previous) = self
            .entries
            .insert(key, CachedCustomProgram { program, last_used })
        {
            // Defensive: never leak a program if an entry already existed under `key`.
            deletes.push(previous.program.program);
        }
        self.shader_names.insert(name.to_owned(), key);
        self.refresh_live();
        deletes
    }

    fn remap_existing(&mut self, name: &str, new_key: ShaderCacheKey) -> Vec<u32> {
        let previous_key = self.shader_names.insert(name.to_owned(), new_key);
        self.touch(new_key);
        let mut deletes = Vec::new();
        if let Some(old_key) = previous_key {
            if old_key != new_key && !self.key_used_by_other_name(old_key, None) {
                if let Some(entry) = self.entries.remove(&old_key) {
                    deletes.push(entry.program.program);
                }
            }
        }
        self.refresh_live();
        deletes
    }

    fn load_named<F>(
        &mut self,
        name: &str,
        key: ShaderCacheKey,
        compile: F,
    ) -> Result<Vec<u32>, String>
    where
        F: FnOnce() -> Result<CustomShaderProgram, String>,
    {
        if self.shader_names.contains_key(name) {
            return Err(format!("custom shader '{name}' is already loaded"));
        }
        if self.lookup(key) {
            self.shader_names.insert(name.to_owned(), key);
            self.refresh_live();
            return Ok(Vec::new());
        }
        let plan = self.plan_insertion(key, None)?;
        let program = compile()?;
        Ok(self.register_program(name, key, program, plan))
    }

    fn reload_named<F>(
        &mut self,
        name: &str,
        new_key: ShaderCacheKey,
        compile: F,
    ) -> Result<(ReloadOutcome, Vec<u32>), String>
    where
        F: FnOnce() -> Result<CustomShaderProgram, String>,
    {
        let Some(&old_key) = self.shader_names.get(name) else {
            return Err(format!("custom shader '{name}' is not loaded"));
        };
        if old_key == new_key {
            return Ok((ReloadOutcome::Unchanged, Vec::new()));
        }
        if self.lookup(new_key) {
            let deletes = self.remap_existing(name, new_key);
            return Ok((ReloadOutcome::Reloaded, deletes));
        }
        let plan = self.plan_insertion(new_key, Some((name, old_key)))?;
        let program = compile()?;
        let deletes = self.register_program(name, new_key, program, plan);
        Ok((ReloadOutcome::Reloaded, deletes))
    }

    fn upload_material<C, I, A>(
        &mut self,
        handle: ResourceHandle,
        name: &str,
        key: Option<ShaderCacheKey>,
        compile: C,
        install: I,
        abort_new: A,
    ) -> Result<Vec<u32>, String>
    where
        C: FnOnce() -> Result<CustomShaderProgram, String>,
        I: FnOnce(&CustomShaderProgram) -> Result<(), String>,
        A: FnOnce(u32),
    {
        if self.material_names.contains_key(&handle) {
            return Err("material handle is already uploaded".to_string());
        }
        if let Some(existing_key) = self.shader_names.get(name).copied() {
            let result = match self.entries.get(&existing_key) {
                Some(entry) => install(&entry.program),
                None => Err(format!("custom shader '{name}' is not loaded")),
            };
            result?;
            self.material_names.insert(handle, name.to_owned());
            self.refresh_live();
            return Ok(Vec::new());
        }
        let Some(key) = key else {
            return Err(format!("custom shader '{name}' is missing a cache key"));
        };
        if self.lookup(key) {
            let result = match self.entries.get(&key) {
                Some(entry) => install(&entry.program),
                None => Err(format!("custom shader '{name}' is not loaded")),
            };
            result?;
            self.shader_names.insert(name.to_owned(), key);
            self.material_names.insert(handle, name.to_owned());
            self.refresh_live();
            return Ok(Vec::new());
        }
        let plan = self.plan_insertion(key, None)?;
        let program = compile()?;
        if let Err(error) = install(&program) {
            abort_new(program.program);
            return Err(error);
        }
        let deletes = self.register_program(name, key, program, plan);
        self.material_names.insert(handle, name.to_owned());
        Ok(deletes)
    }

    /// Return all GL program handles for deletion and clear every custom shader and
    /// custom material reference. Used by drop/release-all cleanup.
    fn clear(&mut self) -> Vec<u32> {
        let handles: Vec<u32> = self
            .entries
            .values()
            .map(|entry| entry.program.program)
            .collect();
        self.entries.clear();
        self.shader_names.clear();
        self.material_names.clear();
        self.tick = 0;
        self.stats = ShaderCacheStats::default();
        handles
    }
}

/// The GL uniform setter action for a material parameter value.
enum CustomUniformAction {
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    Int(i32),
    Bool(bool),
    Mat4([f32; 16]),
}

/// Map a [`MaterialValue`] to the uniform setter action for custom shader programs.
///
/// Kinds without a matching shader API entry point (`Float`, `Mat3`) are rejected,
/// which keeps the install plan limited to the supported subset.
fn custom_uniform_action(value: &MaterialValue) -> Result<CustomUniformAction, String> {
    match value {
        MaterialValue::Vec2(value) => Ok(CustomUniformAction::Vec2(*value)),
        MaterialValue::Vec3(value) => Ok(CustomUniformAction::Vec3(*value)),
        MaterialValue::Vec4(value) => Ok(CustomUniformAction::Vec4(*value)),
        MaterialValue::Int(value) => Ok(CustomUniformAction::Int(*value)),
        MaterialValue::Bool(value) => Ok(CustomUniformAction::Bool(*value)),
        MaterialValue::Mat4(value) => Ok(CustomUniformAction::Mat4(*value)),
        MaterialValue::Float(_) | MaterialValue::Mat3(_) => Err(format!(
            "custom shader cannot install {} parameter",
            value.kind()
        )),
    }
}

/// Validate a [`MaterialBindings`] plan against a compiled custom program.
///
/// Every bound uniform must have a location, must accept its value kind, and every
/// texture binding must have a sampler location and a texture id for its slot.
fn validate_custom_program_bindings(
    program: &CustomShaderProgram,
    bindings: &MaterialBindings,
    texture_slot_ids: &BTreeMap<String, u32>,
) -> Result<(), String> {
    for binding in &bindings.uniforms {
        let Some(&location) = program.uniform_locations.get(&binding.name) else {
            return Err(format!(
                "custom shader '{}' has no uniform '{}'",
                program.name, binding.name
            ));
        };
        if location < 0 {
            return Err(format!(
                "custom shader '{}' uniform '{}' has no location",
                program.name, binding.name
            ));
        }
        custom_uniform_action(&binding.value)?;
    }
    for binding in &bindings.textures {
        let Some(&location) = program.uniform_locations.get(&binding.sampler) else {
            return Err(format!(
                "custom shader '{}' has no sampler uniform '{}'",
                program.name, binding.sampler
            ));
        };
        if location < 0 {
            return Err(format!(
                "custom shader '{}' sampler uniform '{}' has no location",
                program.name, binding.sampler
            ));
        }
        if !texture_slot_ids.contains_key(&binding.slot) {
            return Err(format!("texture slot '{}' is not uploaded", binding.slot));
        }
    }
    Ok(())
}

/// Compile an arbitrary `ShaderProgram` source and resolve every uniform location
/// from the program's reflection.
fn build_custom_shader_program(
    api: &ShaderApi,
    source: &ShaderProgram,
) -> Result<CustomShaderProgram, String> {
    let reflection = source
        .reflect()
        .map_err(|error| format!("custom shader '{}' is invalid: {error}", source.name))?;
    let vertex = compile_shader_stage_report(api, GL_VERTEX_SHADER, &source.vertex)?;
    let fragment = match compile_shader_stage_report(api, GL_FRAGMENT_SHADER, &source.fragment) {
        Ok(fragment) => fragment,
        Err(error) => {
            // SAFETY: `vertex` was created in the current context.
            unsafe {
                (api.delete_shader)(vertex);
            }
            return Err(error);
        }
    };
    // SAFETY: shader and program objects were created in the current context; every
    // created object is deleted on both success and failure paths.
    unsafe {
        let program = (api.create_program)();
        if program == 0 {
            (api.delete_shader)(vertex);
            (api.delete_shader)(fragment);
            return Err("glCreateProgram returned 0".into());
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
                format!("GLSL program '{}' link failed", source.name)
            } else {
                format!("GLSL program '{}' link failed: {message}", source.name)
            });
        }
        let mut uniform_locations = BTreeMap::new();
        for uniform in &reflection.uniform_types {
            let mut name = uniform.name.as_bytes().to_vec();
            name.push(0);
            let location = (api.get_uniform_location)(program, name.as_ptr().cast());
            uniform_locations.insert(uniform.name.clone(), location);
        }
        Ok(CustomShaderProgram {
            program,
            name: source.name.clone(),
            uniform_locations,
        })
    }
}

/// Install a validated [`MaterialBindings`] plan onto a custom shader program.
///
/// The caller must have validated the plan with [`validate_custom_program_bindings`].
/// This function makes the program current and then installs every uniform value
/// and texture binding. Texture bindings bind the texture to the currently active
/// texture unit and point the sampler uniform at unit 0.
/// The owning GL context must be current on this thread.
unsafe fn install_custom_material(
    api: &ShaderApi,
    program: &CustomShaderProgram,
    bindings: &MaterialBindings,
    texture_slot_ids: &BTreeMap<String, u32>,
) -> Result<(), String> {
    (api.use_program)(program.program);
    for binding in &bindings.uniforms {
        // Validated by `validate_custom_program_bindings`: the uniform exists with
        // a nonnegative location and its value kind is installable.
        let location = program.uniform_locations[&binding.name];
        match custom_uniform_action(&binding.value)? {
            CustomUniformAction::Vec2(values) => {
                (api.uniform_2f)(location, values[0], values[1]);
            }
            CustomUniformAction::Vec3(values) => {
                (api.uniform_3f)(location, values[0], values[1], values[2]);
            }
            CustomUniformAction::Vec4(values) => {
                (api.uniform_4f)(location, values[0], values[1], values[2], values[3]);
            }
            CustomUniformAction::Int(value) => {
                (api.uniform_1i)(location, value);
            }
            CustomUniformAction::Bool(value) => {
                (api.uniform_1i)(location, i32::from(value));
            }
            CustomUniformAction::Mat4(values) => {
                // `MaterialValue::Mat4` is row-major; `glUniformMatrix4fv` with
                // `transpose = 1` uploads it correctly.
                (api.uniform_matrix_4fv)(location, 1, 1, values.as_ptr());
            }
        }
    }
    for binding in &bindings.textures {
        // Validated by `validate_custom_program_bindings`: the sampler exists with
        // a nonnegative location and the slot has a texture id.
        let location = program.uniform_locations[&binding.sampler];
        let texture_id = texture_slot_ids[&binding.slot];
        glBindTexture(GL_TEXTURE_2D, texture_id);
        (api.uniform_1i)(location, 0);
    }
    Ok(())
}

/// Delete GL programs that were removed from the custom shader cache.
///
/// Each handle must belong to the current context and be removed from cache state
/// exactly once. `glUseProgram(0)` detaches any program before deletion.
fn delete_custom_programs(api: &ShaderApi, programs: &[u32]) {
    if programs.is_empty() {
        return;
    }
    // SAFETY: every handle belongs to the current context and was removed from the
    // cache exactly once, so it is deleted here exactly once.
    unsafe {
        for &program in programs {
            (api.use_program)(0);
            (api.delete_program)(program);
        }
    }
}

fn vertex_uniform_component_limit() -> c_int {
    let mut components: c_int = 0;
    // SAFETY: `glGetIntegerv` is a core OpenGL 1.1 query and the owning context is
    // current while `ShaderState::load` constructs the renderer.
    unsafe {
        glGetIntegerv(
            GL_MAX_VERTEX_UNIFORM_COMPONENTS,
            ptr::addr_of_mut!(components),
        );
    }
    components
}

struct SkinnedPrograms {
    untextured: Option<GlShaderProgram>,
    textured: Option<GlShaderProgram>,
    error: Option<String>,
}

/// Vertex uniform components required for a skinned palette plus fixed shader state.
///
/// `components_per_joint` is 16 (`mat4`) for the LBS matrix palette or 8 (two
/// `vec4` real/dual quaternions) for the DQ palette. Returns `c_int::MAX` when the
/// calculation would overflow so the caller rejects the context as insufficient.
fn skinned_palette_required_components(components_per_joint: usize) -> c_int {
    c_int::try_from(
        SKINNED_MAX_JOINTS
            .saturating_mul(components_per_joint)
            .saturating_add(SKINNED_UNIFORM_RESERVED_COMPONENTS),
    )
    .unwrap_or(c_int::MAX)
}

fn try_skinned_dq_program(
    api: &ShaderApi,
    textured: bool,
    flags: ShaderVariantFlags,
) -> Result<GlShaderProgram, String> {
    let mut errors = String::new();
    for version in [
        SkinnedShaderGlslVersion::Glsl120,
        SkinnedShaderGlslVersion::Glsl330,
    ] {
        let source = standard_material_shader_skinned_dq_lit(textured, version);
        match build_shader_program_report_inner(api, &source, flags) {
            Ok(program) => return Ok(program),
            Err(error) => {
                if !errors.is_empty() {
                    errors.push_str("; ");
                }
                errors.push_str(&error);
            }
        }
    }
    Err(if errors.is_empty() {
        if textured {
            "skinned DQ textured shader compilation failed".to_string()
        } else {
            "skinned DQ shader compilation failed".to_string()
        }
    } else {
        errors
    })
}

fn load_skinned_dq_programs(api: &ShaderApi, available_components: c_int) -> SkinnedPrograms {
    // DQ palette: 2 vec4 uniforms per joint = 8 components/joint.
    let required_components = skinned_palette_required_components(8);
    if available_components < required_components {
        return SkinnedPrograms {
            untextured: None,
            textured: None,
            error: Some(format!(
                "skinned DQ shader pipeline requires {required_components} vertex uniform \
                 components for a {SKINNED_MAX_JOINTS}-joint DQ palette but \
                 GL_MAX_VERTEX_UNIFORM_COMPONENTS is {available_components}"
            )),
        };
    }
    let untextured_flags = ShaderVariantFlags {
        textured: false,
        shading: ShadingMode::Lit,
        skinning: SkinningMode::DualQuaternion,
    };
    let untextured_program = match try_skinned_dq_program(api, false, untextured_flags) {
        Ok(program) => program,
        Err(error) => {
            return SkinnedPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            }
        }
    };
    let textured_flags = ShaderVariantFlags {
        textured: true,
        shading: ShadingMode::Lit,
        skinning: SkinningMode::DualQuaternion,
    };
    match try_skinned_dq_program(api, true, textured_flags) {
        Ok(textured) => SkinnedPrograms {
            untextured: Some(untextured_program),
            textured: Some(textured),
            error: None,
        },
        Err(error) => {
            unsafe {
                (api.delete_program)(untextured_program.program);
            }
            SkinnedPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            }
        }
    }
}

fn load_skinned_programs(api: &ShaderApi, available_components: c_int) -> SkinnedPrograms {
    // Skinned lit programs require enough vertex uniform components for the whole
    // matrix palette plus the fixed material/lighting uniforms.
    let required_components = skinned_palette_required_components(16);
    if available_components < required_components {
        return SkinnedPrograms {
            untextured: None,
            textured: None,
            error: Some(format!(
                "skinned shader pipeline requires {required_components} vertex uniform \
                 components for a {SKINNED_MAX_JOINTS}-joint matrix palette but \
                 GL_MAX_VERTEX_UNIFORM_COMPONENTS is {available_components}"
            )),
        };
    }
    let untextured = match build_shader_program_report(
        api,
        &standard_material_shader_skinned_lit(false),
        false,
        true,
        true,
    ) {
        Ok(program) => program,
        Err(error) => {
            return SkinnedPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            };
        }
    };
    match build_shader_program_report(
        api,
        &standard_material_shader_skinned_lit(true),
        true,
        true,
        true,
    ) {
        Ok(textured) => SkinnedPrograms {
            untextured: Some(untextured),
            textured: Some(textured),
            error: None,
        },
        Err(error) => {
            // SAFETY: `untextured` belongs to the current context and is deleted once.
            unsafe {
                (api.delete_program)(untextured.program);
            }
            SkinnedPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            }
        }
    }
}

struct PbrPrograms {
    untextured: Option<GlShaderProgram>,
    textured: Option<GlShaderProgram>,
    error: Option<String>,
}

/// Build both GLSL 120 PBR lit programs.
///
/// Both variants must compile and expose every uniform required by the PBR contract
/// (`u_albedo`, `u_metallic`, `u_roughness`, `u_emissive`, lighting and matrices).
/// A failure in either variant deletes the other program and records a typed reason
/// so PBR materials fail explicitly instead of silently falling back to Lambert.
fn load_pbr_programs(api: &ShaderApi) -> PbrPrograms {
    let untextured =
        match build_pbr_shader_program_report(api, &standard_material_shader_pbr_lit(false), false)
        {
            Ok(program) => program,
            Err(error) => {
                return PbrPrograms {
                    untextured: None,
                    textured: None,
                    error: Some(error),
                };
            }
        };
    match build_pbr_shader_program_report(api, &standard_material_shader_pbr_lit(true), true) {
        Ok(textured) => PbrPrograms {
            untextured: Some(untextured),
            textured: Some(textured),
            error: None,
        },
        Err(error) => {
            // SAFETY: `untextured` belongs to the current context and is deleted once.
            unsafe {
                (api.delete_program)(untextured.program);
            }
            PbrPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            }
        }
    }
}

/// Build both GLSL 120 PBR lit skinned LBS programs.
///
/// Uses the same matrix-palette uniform budget as [`load_skinned_programs`] and
/// requires every PBR and skinning uniform/attribute to link. A failure in either
/// variant deletes the other program and records a typed reason so PBR skinned draws
/// fail explicitly instead of falling back to Lambert.
fn load_pbr_skinned_programs(api: &ShaderApi, available_components: c_int) -> SkinnedPrograms {
    let required_components = skinned_palette_required_components(16);
    if available_components < required_components {
        return SkinnedPrograms {
            untextured: None,
            textured: None,
            error: Some(format!(
                "PBR skinned shader pipeline requires {required_components} vertex uniform \
                 components for a {SKINNED_MAX_JOINTS}-joint matrix palette but \
                 GL_MAX_VERTEX_UNIFORM_COMPONENTS is {available_components}"
            )),
        };
    }
    let untextured_flags = ShaderVariantFlags {
        textured: false,
        shading: ShadingMode::Pbr,
        skinning: SkinningMode::Matrix,
    };
    let untextured = match build_shader_program_report_inner(
        api,
        &standard_material_shader_pbr_skinned_lit(false),
        untextured_flags,
    ) {
        Ok(program) => program,
        Err(error) => {
            return SkinnedPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            };
        }
    };
    let textured_flags = ShaderVariantFlags {
        textured: true,
        shading: ShadingMode::Pbr,
        skinning: SkinningMode::Matrix,
    };
    match build_shader_program_report_inner(
        api,
        &standard_material_shader_pbr_skinned_lit(true),
        textured_flags,
    ) {
        Ok(textured) => SkinnedPrograms {
            untextured: Some(untextured),
            textured: Some(textured),
            error: None,
        },
        Err(error) => {
            // SAFETY: `untextured` belongs to the current context and is deleted once.
            unsafe {
                (api.delete_program)(untextured.program);
            }
            SkinnedPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            }
        }
    }
}

fn try_pbr_skinned_dq_program(
    api: &ShaderApi,
    textured: bool,
    flags: ShaderVariantFlags,
) -> Result<GlShaderProgram, String> {
    let mut errors = String::new();
    for version in [
        SkinnedShaderGlslVersion::Glsl120,
        SkinnedShaderGlslVersion::Glsl330,
    ] {
        let source = standard_material_shader_pbr_skinned_dq_lit(textured, version);
        match build_shader_program_report_inner(api, &source, flags) {
            Ok(program) => return Ok(program),
            Err(error) => {
                if !errors.is_empty() {
                    errors.push_str("; ");
                }
                errors.push_str(&error);
            }
        }
    }
    Err(if errors.is_empty() {
        if textured {
            "PBR skinned DQ textured shader compilation failed".to_string()
        } else {
            "PBR skinned DQ shader compilation failed".to_string()
        }
    } else {
        errors
    })
}

/// Build both PBR lit skinned DQ programs with GLSL 120/330 fallback.
///
/// DQ uses half the palette uniform components of the matrix path (8 per joint),
/// so it can remain available on contexts that cannot fit the 64-joint matrix
/// palette. Failures delete any partial program and record a typed reason in
/// `pbr_skinned_dq_error`.
fn load_pbr_skinned_dq_programs(api: &ShaderApi, available_components: c_int) -> SkinnedPrograms {
    let required_components = skinned_palette_required_components(8);
    if available_components < required_components {
        return SkinnedPrograms {
            untextured: None,
            textured: None,
            error: Some(format!(
                "PBR skinned DQ shader pipeline requires {required_components} vertex uniform \
                 components for a {SKINNED_MAX_JOINTS}-joint DQ palette but \
                 GL_MAX_VERTEX_UNIFORM_COMPONENTS is {available_components}"
            )),
        };
    }
    let untextured_flags = ShaderVariantFlags {
        textured: false,
        shading: ShadingMode::Pbr,
        skinning: SkinningMode::DualQuaternion,
    };
    let untextured_program = match try_pbr_skinned_dq_program(api, false, untextured_flags) {
        Ok(program) => program,
        Err(error) => {
            return SkinnedPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            };
        }
    };
    let textured_flags = ShaderVariantFlags {
        textured: true,
        shading: ShadingMode::Pbr,
        skinning: SkinningMode::DualQuaternion,
    };
    match try_pbr_skinned_dq_program(api, true, textured_flags) {
        Ok(textured) => SkinnedPrograms {
            untextured: Some(untextured_program),
            textured: Some(textured),
            error: None,
        },
        Err(error) => {
            // SAFETY: `untextured_program` belongs to the current context and is deleted once.
            unsafe {
                (api.delete_program)(untextured_program.program);
            }
            SkinnedPrograms {
                untextured: None,
                textured: None,
                error: Some(error),
            }
        }
    }
}

impl ShaderState {
    /// Build all shader programs for the current context.
    ///
    /// Returns a typed diagnostic instead of `None` so the renderer can report why the
    /// fixed-function fallback is active (missing GL 2.0 entry points vs. a GLSL
    /// compile/link failure vs. insufficient vertex uniform components).
    fn load_report() -> Result<Self, String> {
        let api = ShaderApi::load().ok_or_else(|| {
            "OpenGL 2.0 shader entry points are missing (legacy OpenGL 1.1 context)".to_string()
        })?;
        let untextured = build_shader_program_report(
            &api,
            &standard_material_shader(false),
            false,
            false,
            false,
        )?;
        let textured = match build_shader_program_report(
            &api,
            &standard_material_shader(true),
            true,
            false,
            false,
        ) {
            Ok(program) => program,
            Err(error) => {
                // SAFETY: program id belongs to the current context and is deleted once.
                unsafe {
                    (api.delete_program)(untextured.program);
                }
                return Err(error);
            }
        };
        // Lit programs are optional: any failure keeps the base shader path intact.
        let lit_untextured = build_shader_program_report(
            &api,
            &standard_material_shader_lit(false),
            false,
            true,
            false,
        )
        .ok();
        let lit_textured = build_shader_program_report(
            &api,
            &standard_material_shader_lit(true),
            true,
            true,
            false,
        )
        .ok();
        // PBR programs are optional for legacy materials but required for `Material.pbr`.
        let pbr = load_pbr_programs(&api);
        let skinned = load_skinned_programs(&api, vertex_uniform_component_limit());
        let skinned_dq = load_skinned_dq_programs(&api, vertex_uniform_component_limit());
        let pbr_skinned = load_pbr_skinned_programs(&api, vertex_uniform_component_limit());
        let pbr_skinned_dq = load_pbr_skinned_dq_programs(&api, vertex_uniform_component_limit());
        // Prefer GLSL 330 instanced shaders on core-profile contexts, then fall back to 120.
        let particle_untextured = build_particle_shader_program_report(
            &api,
            &particle_billboard_instanced_shader_330(false),
            false,
        )
        .ok()
        .or_else(|| {
            build_particle_shader_program_report(
                &api,
                &particle_billboard_instanced_shader(false),
                false,
            )
            .ok()
        });
        let particle_textured = build_particle_shader_program_report(
            &api,
            &particle_billboard_instanced_shader_330(true),
            true,
        )
        .ok()
        .or_else(|| {
            build_particle_shader_program_report(
                &api,
                &particle_billboard_instanced_shader(true),
                true,
            )
            .ok()
        });
        Ok(Self {
            api,
            untextured,
            textured,
            lit_untextured,
            lit_textured,
            pbr_untextured: pbr.untextured,
            pbr_textured: pbr.textured,
            pbr_error: pbr.error,
            skinned_untextured: skinned.untextured,
            skinned_textured: skinned.textured,
            skinned_error: skinned.error,
            skinned_dq_untextured: skinned_dq.untextured,
            skinned_dq_textured: skinned_dq.textured,
            skinned_dq_error: skinned_dq.error,
            pbr_skinned_untextured: pbr_skinned.untextured,
            pbr_skinned_textured: pbr_skinned.textured,
            pbr_skinned_error: pbr_skinned.error,
            pbr_skinned_dq_untextured: pbr_skinned_dq.untextured,
            pbr_skinned_dq_textured: pbr_skinned_dq.textured,
            pbr_skinned_dq_error: pbr_skinned_dq.error,
            particle_untextured,
            particle_textured,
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
            if let Some(program) = self.pbr_untextured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.pbr_textured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.skinned_untextured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.skinned_textured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.skinned_dq_untextured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.skinned_dq_textured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.pbr_skinned_untextured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.pbr_skinned_textured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.pbr_skinned_dq_untextured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.pbr_skinned_dq_textured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.particle_untextured.as_ref() {
                (self.api.delete_program)(program.program);
            }
            if let Some(program) = self.particle_textured.as_ref() {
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
        // Boxed to keep `UiShaderState` small; `ShaderApi` is a large function table.
        api: Box<ShaderApi>,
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
/// Scaled variant: UI vertices are authored in logical viewport coordinates (for example
/// 1920x1080 HUD space) but drawn into a physical framebuffer (for example 2560x1440
/// fullscreen). Clip rectangles must be scaled to physical pixels before glScissor.
///
/// Returns `None` for zero logical/physical dimensions, empty or non-finite rectangles,
/// rectangles completely outside the framebuffer, or coordinates that do not fit the
/// signed 32-bit range of `glScissor`.
fn ui_scissor_rect_scaled(
    clip: ClipRect,
    logical: [u32; 2],
    physical: [u32; 2],
) -> Option<GlScissor> {
    if logical[0] == 0 || logical[1] == 0 || physical[0] == 0 || physical[1] == 0 {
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
    let width = f64::from(physical[0]);
    let height = f64::from(physical[1]);
    let logical_width = f64::from(logical[0]);
    let logical_height = f64::from(logical[1]);
    // Multiply before dividing so integer-ratio scaling (1920->2560) stays exact in
    // f64 instead of rounding through a precomputed repeating-binary scale factor.
    let x0 = (f64::from(rect.min.x) * width / logical_width)
        .floor()
        .clamp(0.0, width);
    let x1 = (f64::from(rect.max.x) * width / logical_width)
        .ceil()
        .clamp(0.0, width);
    let y0 = (f64::from(rect.min.y) * height / logical_height)
        .floor()
        .clamp(0.0, height);
    let y1 = (f64::from(rect.max.y) * height / logical_height)
        .ceil()
        .clamp(0.0, height);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let x0 = x0 as u32;
    let x1 = x1 as u32;
    let y1 = y1 as u32;
    let flipped_y = physical[1].checked_sub(y1)?;
    Some(GlScissor {
        x: i32::try_from(x0).ok()?,
        y: i32::try_from(flipped_y).ok()?,
        width: i32::try_from(x1.checked_sub(x0)?).ok()?,
        height: i32::try_from(y1.checked_sub(y0 as u32)?).ok()?,
    })
}
/// Physical framebuffer viewport used for UI scaling and scissor clipping.
///
/// Before `begin_frame` records a real framebuffer size the renderer viewport stays
/// `[0, 0]`, in which case the logical UI viewport is used unchanged (scale 1:1).
fn ui_physical_viewport(renderer_viewport: [u32; 2], logical_viewport: [u32; 2]) -> [u32; 2] {
    if renderer_viewport[0] != 0 && renderer_viewport[1] != 0 {
        renderer_viewport
    } else {
        logical_viewport
    }
}

#[cfg(test)]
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

struct UiBatchDrawContext<'a> {
    atlases: &'a BTreeMap<u32, TextureAsset>,
    viewport: [u32; 2],
    physical_viewport: [u32; 2],
    api: ShaderApi,
    program: UiShaderProgram,
}

fn draw_ui_batch(
    batch: &UiBatch,
    context: &UiBatchDrawContext<'_>,
    cleanup: &mut UiDrawCleanup,
    atlas_textures: &mut BTreeMap<u32, u32>,
) -> Result<(), String> {
    let atlases = context.atlases;
    let viewport = context.viewport;
    let physical_viewport = context.physical_viewport;
    let api = context.api;
    let program = context.program;
    if !ui_batch_has_draw(batch) {
        return Ok(());
    }
    let scissor = match batch.scissor {
        Some(clip) => match ui_scissor_rect_scaled(clip, viewport, physical_viewport) {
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
        glDrawElements(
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
    physical_viewport: [u32; 2],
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
    let context = UiBatchDrawContext {
        atlases,
        viewport,
        physical_viewport,
        api,
        program,
    };
    for batch in &list.batches {
        draw_ui_batch(batch, &context, &mut cleanup, &mut atlas_textures)?;
    }
    Ok(())
}

/// Precomputed flat client-side arrays for GPU linear blend skinning.
///
/// Built once during `upload_skinned_mesh`; the draw path reads these slices directly so a
/// successful `DrawSkinned` submission performs no heap allocations. Four tightly packed
/// `vec4` streams cover up to eight influences: `joints0`/`weights0` bind to
/// `a_joints`/`a_weights` and `joints1`/`weights1` bind to
/// `a_joints2`/`a_weights2`. Unused influence slots carry joint `0.0` and weight
/// `0.0` so the shader never fetches an unintended bone, and legacy four-influence
/// meshes upload a zero-filled second block.
#[derive(Debug)]
struct SkinnedMeshData {
    positions: Vec<f32>,
    uvs: Vec<f32>,
    normals: Vec<f32>,
    joints0: Vec<f32>,
    weights0: Vec<f32>,
    joints1: Vec<f32>,
    weights1: Vec<f32>,
    indices: Vec<u32>,
    max_joint_used: u16,
}

/// Column-major joint palette matrices (`16 * joint_count` floats) and fixed joint count.
///
/// Also stores a packed dual-quaternion palette (`real/dual` vec4 per joint) so the
/// renderer can use the DQ GPU path when available and fall back to matrix skinning.
#[derive(Debug)]
struct PaletteData {
    matrices: Vec<f32>,
    dq_real: Vec<f32>,
    dq_dual: Vec<f32>,
    joint_count: usize,
}

/// CPU-skin one vertex using column-major palette matrices (fixed-function fallback
/// used when OpenGL shader entry points are unavailable).
fn skin_vertex_cpu(mesh: &SkinnedMeshData, palette: &PaletteData, vertex: usize) -> [f32; 3] {
    let pos_base = vertex.saturating_mul(3);
    let weight_base = vertex.saturating_mul(SKIN_ATTRIBUTE_BLOCK_FLOATS);
    let x = mesh.positions.get(pos_base).copied().unwrap_or(0.0);
    let y = mesh.positions.get(pos_base + 1).copied().unwrap_or(0.0);
    let z = mesh.positions.get(pos_base + 2).copied().unwrap_or(0.0);
    let mut out = [0.0_f32; 3];
    for block in 0..SKIN_ATTRIBUTE_BLOCKS {
        let (joint_stream, weight_stream) = if block == 0 {
            (&mesh.joints0, &mesh.weights0)
        } else {
            (&mesh.joints1, &mesh.weights1)
        };
        for k in 0..SKIN_ATTRIBUTE_BLOCK_FLOATS {
            let weight = weight_stream.get(weight_base + k).copied().unwrap_or(0.0);
            if weight == 0.0 {
                continue;
            }
            let joint = joint_stream.get(weight_base + k).copied().unwrap_or(0.0);
            let joint_index = (joint.max(0.0) as usize).min(palette.joint_count.saturating_sub(1));
            let base = joint_index.saturating_mul(16);
            let Some(m) = palette.matrices.get(base..base + 16) else {
                continue;
            };
            out[0] += weight * (m[0] * x + m[4] * y + m[8] * z + m[12]);
            out[1] += weight * (m[1] * x + m[5] * y + m[9] * z + m[13]);
            out[2] += weight * (m[2] * x + m[6] * y + m[10] * z + m[14]);
        }
    }
    out
}

fn build_skinned_mesh_data(
    mesh: &MeshAsset,
    weights: &[SkinWeights],
) -> Result<SkinnedMeshData, String> {
    validate_skinned_mesh(mesh, weights)?;
    let vertex_count = mesh.vertices.len();
    let normals = mesh
        .normals()
        .filter(|normals| normals.len() == vertex_count)
        .ok_or_else(|| "skinned mesh requires one normal per vertex".to_string())?;
    let mut positions = Vec::with_capacity(vertex_count.saturating_mul(3));
    let mut uvs = Vec::with_capacity(vertex_count.saturating_mul(2));
    let mut normal_values = Vec::with_capacity(vertex_count.saturating_mul(3));
    for vertex in &mesh.vertices {
        positions.extend_from_slice(&vertex.position);
        uvs.extend_from_slice(&vertex.uv);
    }
    for normal in normals {
        normal_values.extend_from_slice(normal);
    }
    let packed = pack_skin_attributes(weights);
    Ok(SkinnedMeshData {
        positions,
        uvs,
        normals: normal_values,
        joints0: packed.joints0,
        weights0: packed.weights0,
        joints1: packed.joints1,
        weights1: packed.weights1,
        indices: mesh.indices.clone(),
        max_joint_used: skinned_max_joint_used(weights),
    })
}

/// Convert a `Motor` palette to tightly packed column-major matrices for upload.
fn palette_motor_to_matrices(palette: &[Motor]) -> Result<Vec<f32>, String> {
    if palette.is_empty() || palette.len() > SKINNED_MAX_JOINTS {
        return Err(format!(
            "skinned palette joint count {} must be in 1..={SKINNED_MAX_JOINTS}",
            palette.len()
        ));
    }
    let mut matrices = Vec::with_capacity(palette.len().saturating_mul(16));
    for (index, motor) in palette.iter().enumerate() {
        let matrix = motor_to_palette_matrix(motor, index)?;
        matrices.extend_from_slice(&matrix);
    }
    Ok(matrices)
}

/// Transactionally overwrite `out` with the converted palette matrices.
///
/// All conversions are staged in a fixed stack buffer before copying, so an invalid motor
/// leaves the previous palette untouched and an update never allocates.
fn write_palette_matrices(palette: &[Motor], out: &mut [f32]) -> Result<(), String> {
    if palette.is_empty() || palette.len() > SKINNED_MAX_JOINTS {
        return Err(format!(
            "skinned palette joint count {} must be in 1..={SKINNED_MAX_JOINTS}",
            palette.len()
        ));
    }
    let expected = palette
        .len()
        .checked_mul(16)
        .ok_or_else(|| "skinned palette float count overflows usize".to_string())?;
    if out.len() != expected {
        return Err(format!(
            "skinned palette buffer holds {} floats but {} joints require {expected}",
            out.len(),
            palette.len()
        ));
    }
    let mut staged = [0.0_f32; SKINNED_MAX_JOINTS * 16];
    for (index, motor) in palette.iter().enumerate() {
        let matrix = motor_to_palette_matrix(motor, index)?;
        let start = index.saturating_mul(16);
        let destination = staged
            .get_mut(start..start + 16)
            .ok_or_else(|| "skinned palette joint index exceeds staging buffer".to_string())?;
        destination.copy_from_slice(&matrix);
    }
    out.copy_from_slice(&staged[..expected]);
    Ok(())
}

fn palette_motor_to_dq(palette: &[Motor]) -> Result<(Vec<f32>, Vec<f32>), String> {
    if palette.is_empty() || palette.len() > SKINNED_MAX_JOINTS {
        return Err(format!(
            "skinned palette joint count {} must be in 1..={SKINNED_MAX_JOINTS}",
            palette.len()
        ));
    }
    let mut real = Vec::with_capacity(palette.len().saturating_mul(4));
    let mut dual = Vec::with_capacity(palette.len().saturating_mul(4));
    for (index, motor) in palette.iter().enumerate() {
        let packed = crate::skinning::pack_motor_dual_quaternion(motor).map_err(|error| {
            format!("skinned palette joint {index} cannot be packed as DQ: {error}")
        })?;
        real.extend_from_slice(&packed.real);
        dual.extend_from_slice(&packed.dual);
    }
    Ok((real, dual))
}

fn write_palette_dq(
    palette: &[Motor],
    out_real: &mut [f32],
    out_dual: &mut [f32],
) -> Result<(), String> {
    if palette.is_empty() || palette.len() > SKINNED_MAX_JOINTS {
        return Err(format!(
            "skinned palette joint count {} must be in 1..={SKINNED_MAX_JOINTS}",
            palette.len()
        ));
    }
    let expected = palette
        .len()
        .checked_mul(4)
        .ok_or_else(|| "skinned DQ palette float count overflows usize".to_string())?;
    if out_real.len() != expected || out_dual.len() != expected {
        return Err(format!(
            "skinned DQ palette buffers hold {}/{} floats but {} joints require {expected}",
            out_real.len(),
            out_dual.len(),
            palette.len()
        ));
    }
    let mut staged_real = [0.0_f32; SKINNED_MAX_JOINTS * 4];
    let mut staged_dual = [0.0_f32; SKINNED_MAX_JOINTS * 4];
    for (index, motor) in palette.iter().enumerate() {
        let packed = crate::skinning::pack_motor_dual_quaternion(motor).map_err(|error| {
            format!("skinned palette joint {index} cannot be packed as DQ: {error}")
        })?;
        let start = index.saturating_mul(4);
        let end = start + 4;
        staged_real
            .get_mut(start..end)
            .ok_or_else(|| "skinned DQ palette joint index exceeds staging buffer".to_string())?
            .copy_from_slice(&packed.real);
        staged_dual
            .get_mut(start..end)
            .ok_or_else(|| "skinned DQ palette joint index exceeds staging buffer".to_string())?
            .copy_from_slice(&packed.dual);
    }
    out_real.copy_from_slice(&staged_real[..expected]);
    out_dual.copy_from_slice(&staged_dual[..expected]);
    Ok(())
}

/// Packed point-light uniforms for the GLSL 120 lit/skinned programs.
///
/// `positions[i]` is `[x, y, z, range]` and `colors[i]` is `[r, g, b, 1.0]` for
/// active lights; inactive slots are zeroed. `direction` is normalized; if the
/// lighting state was not validated (the command path validates), the default
/// direction is used as a safe fallback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PackedLighting {
    pub ambient: [f32; 3],
    pub direction: [f32; 3],
    pub direction_color: [f32; 3],
    pub point_positions: [f32; MAX_RENDER_POINT_LIGHTS * 4],
    pub point_colors: [f32; MAX_RENDER_POINT_LIGHTS * 4],
    pub point_light_count: c_int,
}

/// Convert a validated [`RenderLighting`] into packed GL uniform arrays.
pub(crate) fn pack_lighting(lighting: &RenderLighting) -> PackedLighting {
    let direction = normalize_direction(lighting.direction).unwrap_or(DEFAULT_LIGHT_DIR);
    let mut point_positions = [0.0_f32; MAX_RENDER_POINT_LIGHTS * 4];
    let mut point_colors = [0.0_f32; MAX_RENDER_POINT_LIGHTS * 4];
    let count = usize::from(lighting.point_light_count).min(MAX_RENDER_POINT_LIGHTS);
    for (index, light) in lighting.point_lights.iter().take(count).enumerate() {
        let base = index * 4;
        point_positions[base] = light.position[0];
        point_positions[base + 1] = light.position[1];
        point_positions[base + 2] = light.position[2];
        point_positions[base + 3] = light.range;
        point_colors[base] = light.color[0];
        point_colors[base + 1] = light.color[1];
        point_colors[base + 2] = light.color[2];
        point_colors[base + 3] = 1.0;
    }
    PackedLighting {
        ambient: lighting.ambient,
        direction,
        direction_color: lighting.direction_color,
        point_positions,
        point_colors,
        point_light_count: count as c_int,
    }
}

/// Packed uniform values for the PBR fragment color grade block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PackedColorGrade {
    pub enabled: c_int,
    pub exposure_ev: f32,
    pub tone_map: c_int,
    pub gamma: f32,
    pub contrast: f32,
    pub saturation: f32,
    pub temperature: f32,
    pub tint: f32,
    pub vignette: f32,
    pub viewport: [f32; 2],
}

fn tone_map_shader_index(operator: ToneMapOperator) -> c_int {
    match operator {
        ToneMapOperator::None => 0,
        ToneMapOperator::Reinhard => 1,
        ToneMapOperator::AcesFitted => 2,
        ToneMapOperator::Neutral => 3,
        ToneMapOperator::Filmic => 4,
    }
}

fn color_grade_viewport_size(viewport: [u32; 2]) -> [f32; 2] {
    [
        if viewport[0] == 0 {
            1.0
        } else {
            viewport[0] as f32
        },
        if viewport[1] == 0 {
            1.0
        } else {
            viewport[1] as f32
        },
    ]
}

/// Convert the active color grade state and draw viewport into GL uniform values.
///
/// `None` produces disabled (`u_grade_enabled = 0`) neutral values so the shader
/// takes its unmodified legacy path. `Some(settings)` validates first and maps
/// `ToneMapOperator` to its GLSL integer id. Invalid settings return the typed
/// [`ColorGradeError`].
pub(crate) fn pack_color_grade(
    settings: Option<&ColorGradeSettings>,
    viewport: [u32; 2],
) -> Result<PackedColorGrade, ColorGradeError> {
    let viewport = color_grade_viewport_size(viewport);
    let Some(settings) = settings else {
        return Ok(PackedColorGrade {
            enabled: 0,
            exposure_ev: 0.0,
            tone_map: 0,
            gamma: 1.0,
            contrast: 1.0,
            saturation: 1.0,
            temperature: 0.0,
            tint: 0.0,
            vignette: 0.0,
            viewport,
        });
    };
    settings.validate()?;
    Ok(PackedColorGrade {
        enabled: 1,
        exposure_ev: settings.exposure_ev,
        tone_map: tone_map_shader_index(settings.tone_map),
        gamma: settings.gamma,
        contrast: settings.contrast,
        saturation: settings.saturation,
        temperature: settings.temperature,
        tint: settings.tint,
        vignette: settings.vignette_intensity,
        viewport,
    })
}

/// Validated color grade state with transactional set/clear semantics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct ColorGradeState {
    settings: Option<ColorGradeSettings>,
}

impl ColorGradeState {
    fn set(&mut self, settings: &ColorGradeSettings) -> Result<(), ColorGradeError> {
        settings.validate()?;
        self.settings = Some(*settings);
        Ok(())
    }

    fn clear(&mut self) {
        self.settings = None;
    }

    fn settings(&self) -> Option<ColorGradeSettings> {
        self.settings
    }

    fn pack(&self, viewport: [u32; 2]) -> Result<PackedColorGrade, ColorGradeError> {
        pack_color_grade(self.settings.as_ref(), viewport)
    }
}

/// Validated PBR uniforms ready for the GLSL PBR lit programs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PbrUniformValues {
    albedo: [f32; 4],
    metallic: f32,
    roughness: f32,
    emissive: [f32; 3],
}

/// Resolved PBR texture-map flags uploaded to the PBR fragment shaders.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PbrTextureFlags {
    metallic_roughness: bool,
    emissive: bool,
    occlusion: bool,
}

/// GL texture ids bound to the PBR texture units 1..3 for one PBR draw.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct PbrTextureBindings {
    metallic_roughness: Option<u32>,
    emissive: Option<u32>,
    occlusion: Option<u32>,
}

/// Derive the shader `u_has_*` flags from configured texture-map slots.
fn pbr_texture_flags(slots: PbrTextureSlots) -> PbrTextureFlags {
    let [metallic_roughness, emissive, occlusion] = slots.handles();
    PbrTextureFlags {
        metallic_roughness: metallic_roughness.is_some(),
        emissive: emissive.is_some(),
        occlusion: occlusion.is_some(),
    }
}

/// Validate that PBR texture maps are only present together with validated PBR params.
fn validate_pbr_texture_slots(material: &Material) -> Result<(), String> {
    if !material.pbr_textures.is_empty() && material.pbr.is_none() {
        return Err("PBR texture maps require material pbr parameters".into());
    }
    Ok(())
}

/// Validate that every configured PBR texture-map handle was uploaded beforehand.
fn validate_pbr_texture_handles<F>(material: &Material, mut is_uploaded: F) -> Result<(), String>
where
    F: FnMut(ResourceHandle) -> bool,
{
    validate_pbr_texture_slots(material)?;
    for handle in material.pbr_textures.handles().into_iter().flatten() {
        if !is_uploaded(handle) {
            return Err(format!(
                "material references an unuploaded PBR texture map handle {handle:?}"
            ));
        }
    }
    Ok(())
}

/// Resolve configured PBR texture-map handles through `resolve`, preserving slot order.
fn resolve_pbr_texture_bindings<F>(
    material: &Material,
    mut resolve: F,
) -> Result<PbrTextureBindings, String>
where
    F: FnMut(ResourceHandle) -> Result<u32, String>,
{
    let mut resolve_slot = |label: &str, handle: Option<ResourceHandle>| match handle {
        Some(handle) => resolve(handle)
            .map(Some)
            .map_err(|error| format!("PBR {label} map: {error}")),
        None => Ok(None),
    };
    Ok(PbrTextureBindings {
        metallic_roughness: resolve_slot(
            "metallic-roughness",
            material.pbr_textures.metallic_roughness,
        )?,
        emissive: resolve_slot("emissive", material.pbr_textures.emissive)?,
        occlusion: resolve_slot("occlusion", material.pbr_textures.occlusion)?,
    })
}

/// Upload PBR texture-map flags/sampler units and bind texture units 1..3.
///
/// # Safety
/// The owning GL context must be current on this thread, `program` must be the active
/// linked program, and every supplied texture id must belong to that context.
unsafe fn bind_pbr_texture_state(
    api: &ShaderApi,
    program: &GlShaderProgram,
    flags: PbrTextureFlags,
    bindings: PbrTextureBindings,
) {
    (api.uniform_1i)(program.u_has_mr_map, c_int::from(flags.metallic_roughness));
    (api.uniform_1i)(program.u_has_emissive_map, c_int::from(flags.emissive));
    (api.uniform_1i)(program.u_has_occlusion_map, c_int::from(flags.occlusion));
    // PBR map samplers always point at units 1..3; unit 0 is the base texture.
    (api.uniform_1i)(program.u_metallic_roughness_map, 1);
    (api.uniform_1i)(program.u_emissive_map, 2);
    (api.uniform_1i)(program.u_occlusion_map, 3);
    let mut bound_map = false;
    for (unit, texture_id) in [
        (GL_TEXTURE1, bindings.metallic_roughness),
        (GL_TEXTURE2, bindings.emissive),
        (GL_TEXTURE3, bindings.occlusion),
    ] {
        if let Some(texture_id) = texture_id {
            (api.active_texture)(unit);
            glBindTexture(GL_TEXTURE_2D, texture_id);
            bound_map = true;
        }
    }
    if bound_map {
        (api.active_texture)(GL_TEXTURE0);
    }
}

/// Unbind PBR texture units 1..3 and restore the active texture unit to 0.
///
/// # Safety
/// The owning GL context must be current on this thread and every bound id must have been
/// created in that context.
unsafe fn unbind_pbr_texture_bindings(api: &ShaderApi, bindings: PbrTextureBindings) {
    let mut changed = false;
    for (unit, texture) in [
        (GL_TEXTURE1, bindings.metallic_roughness),
        (GL_TEXTURE2, bindings.emissive),
        (GL_TEXTURE3, bindings.occlusion),
    ] {
        if texture.is_some() {
            (api.active_texture)(unit);
            glBindTexture(GL_TEXTURE_2D, 0);
            changed = true;
        }
    }
    if changed {
        (api.active_texture)(GL_TEXTURE0);
    }
}

/// Per-draw shader state passed to `bind_shader_draw_state`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ShaderDrawState {
    lit: bool,
    pbr: Option<PbrUniformValues>,
    pbr_flags: PbrTextureFlags,
    pbr_textures: PbrTextureBindings,
}

/// Validate `material.pbr` and extract the values uploaded to the PBR uniforms.
///
/// Returns `Ok(None)` for legacy Lambert/unlit materials; a malformed PBR payload
/// (possible through the public `pbr` field) is rejected with a typed message so it
/// never reaches the GPU.
fn pbr_uniform_values(material: &Material) -> Result<Option<PbrUniformValues>, String> {
    let Some(pbr) = material.pbr.as_ref() else {
        return Ok(None);
    };
    pbr.validate()
        .map_err(|error| format!("invalid PBR material parameters: {error}"))?;
    Ok(Some(PbrUniformValues {
        albedo: pbr.base_color,
        metallic: pbr.metallic,
        roughness: pbr.roughness,
        emissive: pbr.emissive,
    }))
}

fn pbr_program_unavailable_error(textured: bool, reason: Option<&str>) -> String {
    let variant = if textured { "textured" } else { "untextured" };
    match reason {
        Some(reason) => format!(
            "PBR material requires the {variant} PBR shader program, which failed to compile or link: {reason}"
        ),
        None => format!(
            "PBR material requires the {variant} PBR shader program, which is unavailable"
        ),
    }
}

/// Pick the skinned shader program with DQ preferred over the LBS matrix path.
///
/// Returns `(program, use_dq)`. PBR skinned draws use the same preference order but
/// report a PBR-specific error when neither variant is available so they can never
/// silently fall back to the Lambert programs. Legacy Lambert skinned draws keep the
/// existing fallback error wording.
fn select_skinned_program<'a, T>(
    dq_program: Option<&'a T>,
    matrix_program: Option<&'a T>,
    dq_error: Option<&str>,
    matrix_error: Option<&str>,
    pbr: bool,
) -> Result<(&'a T, bool), String> {
    if let Some(program) = dq_program {
        return Ok((program, true));
    }
    if let Some(program) = matrix_program {
        return Ok((program, false));
    }
    if pbr {
        return Err(match (dq_error, matrix_error) {
            (Some(dq), Some(matrix)) => {
                format!("PBR skinned shader programs are unavailable (DQ: {dq}; matrix: {matrix})")
            }
            (Some(dq), None) => format!("PBR skinned shader programs are unavailable: DQ: {dq}"),
            (None, Some(matrix)) => {
                format!("PBR skinned shader programs are unavailable: matrix: {matrix}")
            }
            (None, None) => "PBR skinned shader programs are unavailable".to_string(),
        });
    }
    Err(match (dq_error, matrix_error) {
        (Some(dq), Some(matrix)) => {
            format!("skinned shader programs are unavailable (DQ: {dq}; matrix: {matrix})")
        }
        (Some(dq), None) => dq.to_string(),
        (None, Some(matrix)) => matrix.to_string(),
        (None, None) => "skinned shader programs are unavailable".to_string(),
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IndexedShaderKind {
    UnlitUntextured,
    UnlitTextured,
    LambertUntextured,
    LambertTextured,
    PbrUntextured,
    PbrTextured,
}

/// Choose the indexed draw program variant from material/mesh state.
///
/// PBR materials always require normals and an existing PBR program (never Lambert or
/// the unlit base shader). Legacy materials keep the previous Lambert-with-unlit-fallback
/// selection.
fn select_indexed_shader_kind(
    has_pbr: bool,
    has_normals: bool,
    textured: bool,
) -> Result<IndexedShaderKind, String> {
    if has_pbr {
        if !has_normals {
            return Err("PBR material requires a mesh with per-vertex normals".into());
        }
        Ok(if textured {
            IndexedShaderKind::PbrTextured
        } else {
            IndexedShaderKind::PbrUntextured
        })
    } else if has_normals {
        Ok(if textured {
            IndexedShaderKind::LambertTextured
        } else {
            IndexedShaderKind::LambertUntextured
        })
    } else {
        Ok(if textured {
            IndexedShaderKind::UnlitTextured
        } else {
            IndexedShaderKind::UnlitUntextured
        })
    }
}

fn resolve_indexed_program(
    shaders: &ShaderState,
    kind: IndexedShaderKind,
) -> Result<(&GlShaderProgram, bool), String> {
    match kind {
        IndexedShaderKind::PbrUntextured => match shaders.pbr_untextured.as_ref() {
            Some(program) => Ok((program, true)),
            None => Err(pbr_program_unavailable_error(
                false,
                shaders.pbr_error.as_deref(),
            )),
        },
        IndexedShaderKind::PbrTextured => match shaders.pbr_textured.as_ref() {
            Some(program) => Ok((program, true)),
            None => Err(pbr_program_unavailable_error(
                true,
                shaders.pbr_error.as_deref(),
            )),
        },
        IndexedShaderKind::LambertUntextured => Ok(match shaders.lit_untextured.as_ref() {
            Some(program) => (program, true),
            None => (&shaders.untextured, false),
        }),
        IndexedShaderKind::LambertTextured => Ok(match shaders.lit_textured.as_ref() {
            Some(program) => (program, true),
            None => (&shaders.textured, false),
        }),
        IndexedShaderKind::UnlitUntextured => Ok((&shaders.untextured, false)),
        IndexedShaderKind::UnlitTextured => Ok((&shaders.textured, false)),
    }
}

/// Statistics from a real GPU instanced particle draw.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ParticleGpuStats {
    /// Number of particle instances submitted to the GPU.
    pub instance_count: usize,
    /// Number of GPU draw calls issued.
    pub draw_calls: usize,
    /// Bytes uploaded to the instance buffer for this draw.
    pub uploaded_bytes: usize,
}

#[derive(Clone, Copy)]
struct ParticleInstancingApi {
    gen_buffers: unsafe extern "system" fn(c_int, *mut u32),
    bind_buffer: unsafe extern "system" fn(u32, u32),
    buffer_data: unsafe extern "system" fn(u32, isize, *const c_void, u32),
    buffer_sub_data: unsafe extern "system" fn(u32, isize, isize, *const c_void),
    delete_buffers: unsafe extern "system" fn(c_int, *const u32),
    vertex_attrib_divisor: unsafe extern "system" fn(u32, u32),
    draw_arrays_instanced: unsafe extern "system" fn(u32, c_int, c_int, c_int),
}

impl ParticleInstancingApi {
    fn load() -> Option<Self> {
        Some(Self {
            gen_buffers: load_proc!("glGenBuffers", unsafe extern "system" fn(c_int, *mut u32)),
            bind_buffer: load_proc!("glBindBuffer", unsafe extern "system" fn(u32, u32)),
            buffer_data: load_proc!(
                "glBufferData",
                unsafe extern "system" fn(u32, isize, *const c_void, u32)
            ),
            buffer_sub_data: load_proc!(
                "glBufferSubData",
                unsafe extern "system" fn(u32, isize, isize, *const c_void)
            ),
            delete_buffers: load_proc!(
                "glDeleteBuffers",
                unsafe extern "system" fn(c_int, *const u32)
            ),
            vertex_attrib_divisor: load_proc!(
                "glVertexAttribDivisor",
                unsafe extern "system" fn(u32, u32)
            ),
            draw_arrays_instanced: load_proc!(
                "glDrawArraysInstanced",
                unsafe extern "system" fn(u32, c_int, c_int, c_int)
            ),
        })
    }
}

struct GlParticleBatch {
    capacity: usize,
    count: usize,
    instance_floats: Vec<f32>,
}

/// Renderer state shared by WGL and GLX contexts. Native context objects stay in the
/// platform modules; the `unsafe` calls inside this type are valid while that context is
/// current on the calling thread.
pub struct GlRenderer {
    viewport: [u32; 2],
    meshes: BTreeMap<ResourceHandle, MeshAsset>,
    skinned_meshes: BTreeMap<ResourceHandle, SkinnedMeshData>,
    palettes: BTreeMap<ResourceHandle, PaletteData>,
    particle_batches: BTreeMap<ResourceHandle, GlParticleBatch>,
    textures: BTreeMap<ResourceHandle, u32>,
    materials: BTreeMap<ResourceHandle, Material>,
    render_targets: BTreeMap<ResourceHandle, GlRenderTarget>,
    bound_target: Option<ResourceHandle>,
    fbo: Option<FboApi>,
    shaders: Option<ShaderState>,
    custom_shaders: CustomShaderState,
    backend_info: String,
    ui_shader: UiShaderState,
    reflection_program: Option<GlPlanarReflectionProgram>,
    reflection_program_error: Option<String>,
    view: Mat4,
    projection: Mat4,
    lighting: RenderLighting,
    color_grade: ColorGradeState,
    grade_viewport: [u32; 2],
    particle_instancing: Option<ParticleInstancingApi>,
    particle_quad_vbo: u32,
    particle_instance_vbo: u32,
    particle_instance_capacity: usize,
    particle_upload_scratch: Vec<f32>,
}

impl Default for GlRenderer {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
struct ParticleDrawParams<'a> {
    view: &'a Mat4,
    projection: &'a Mat4,
    model: &'a Mat4,
    albedo: [f32; 4],
    texture: Option<u32>,
    additive: bool,
    instance_count: usize,
}

impl GlRenderer {
    /// Create a GL renderer for the current context with deterministic shader fallback state.
    pub fn new() -> Self {
        // The platform adapters make the context current before constructing the renderer.
        let (shaders, shader_status) = match ShaderState::load_report() {
            Ok(state) => {
                let skinned_ready =
                    state.skinned_untextured.is_some() && state.skinned_textured.is_some();
                let mut status = if skinned_ready {
                    "ok".to_string()
                } else if let Some(error) = state.skinned_error.as_ref() {
                    format!("base ok; skinned fixed-function: {error}")
                } else {
                    "base ok; skinned unavailable".to_string()
                };
                if let Some(error) = state.pbr_error.as_ref() {
                    status.push_str("; pbr unavailable: ");
                    status.push_str(error);
                }
                if let Some(error) = state.pbr_skinned_error.as_ref() {
                    status.push_str("; pbr skinned unavailable: ");
                    status.push_str(error);
                }
                if let Some(error) = state.pbr_skinned_dq_error.as_ref() {
                    status.push_str("; pbr skinned dq unavailable: ");
                    status.push_str(error);
                }
                (Some(state), status)
            }
            Err(error) => (None, format!("fixed-function fallback: {error}")),
        };
        let fbo = FboApi::load();
        let vendor = gl_string(GL_VENDOR);
        let renderer = gl_string(GL_RENDERER);
        let version = gl_string(GL_VERSION);
        let glsl = gl_string(GL_SHADING_LANGUAGE_VERSION);
        let uniform_limit = vertex_uniform_component_limit();
        let backend_info = format!(
            "GL vendor={vendor} | renderer={renderer} | version={version} | glsl={glsl} | \
             shaders={shader_status} | fbo={} | max_vertex_uniform_components={uniform_limit}",
            if fbo.is_some() { "yes" } else { "no" }
        );
        // Probe setup may leave GL errors on failure paths; clear them so they are not
        // reported as errors of the first frame.
        // SAFETY: reads and clears GL's per-thread error flag while the context is current.
        unsafe {
            glGetError();
        }
        Self {
            // `[0, 0]` means no frame has established a physical framebuffer size yet;
            // callers fall back to their logical viewport until `begin_frame` runs.
            viewport: [0, 0],
            meshes: BTreeMap::new(),
            skinned_meshes: BTreeMap::new(),
            palettes: BTreeMap::new(),
            particle_batches: BTreeMap::new(),
            textures: BTreeMap::new(),
            materials: BTreeMap::new(),
            render_targets: BTreeMap::new(),
            bound_target: None,
            fbo,
            shaders,
            custom_shaders: CustomShaderState::new(MAX_CACHED_PROGRAMS),
            backend_info,
            ui_shader: UiShaderState::Unloaded,
            reflection_program: None,
            reflection_program_error: None,
            view: identity(),
            projection: identity(),
            lighting: RenderLighting::default(),
            color_grade: ColorGradeState::default(),
            grade_viewport: [0, 0],
            particle_instancing: ParticleInstancingApi::load(),
            particle_quad_vbo: 0,
            particle_instance_vbo: 0,
            particle_instance_capacity: 0,
            particle_upload_scratch: Vec::new(),
        }
    }

    /// Validate and enable PBR color grading/tone mapping for subsequent draws.
    ///
    /// Applies to PBR fragment programs (non-skinned and skinned LBS/DQ, GLSL
    /// 120/330). Legacy Lambert/unlit programs ignore it. Invalid settings return the
    /// typed [`ColorGradeError`] and leave the previous state unchanged.
    pub fn set_color_grade(
        &mut self,
        settings: &ColorGradeSettings,
    ) -> Result<(), ColorGradeError> {
        self.color_grade.set(settings)
    }

    /// Disable PBR color grading/tone mapping (restores byte-identical default output).
    pub fn clear_color_grade(&mut self) {
        self.color_grade.clear();
    }

    /// Return the active color grade settings, or `None` when grading is disabled.
    #[must_use]
    pub fn color_grade(&self) -> Option<ColorGradeSettings> {
        self.color_grade.settings()
    }

    fn ensure_ui_shader(&mut self) -> Result<(ShaderApi, UiShaderProgram), String> {
        match &self.ui_shader {
            UiShaderState::Ready { api, program } => return Ok((**api, *program)),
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
                self.ui_shader = UiShaderState::Ready {
                    api: Box::new(api),
                    program,
                };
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
        state: ShaderDrawState,
    ) -> Result<(), String> {
        let ShaderDrawState {
            lit,
            pbr,
            pbr_flags,
            pbr_textures,
        } = state;
        let color_grade = if pbr.is_some() {
            Some(
                self.color_grade
                    .pack(self.grade_viewport)
                    .map_err(|error| format!("invalid color grade: {error}"))?,
            )
        } else {
            None
        };
        (api.use_program)(program.program);
        // `render.rs` matrices are stored column-major, matching OpenGL's default
        // non-transposed uniform layout.
        (api.uniform_matrix_4fv)(program.u_projection, 1, 0, self.projection.as_ptr());
        (api.uniform_matrix_4fv)(program.u_view, 1, 0, self.view.as_ptr());
        (api.uniform_matrix_4fv)(program.u_model, 1, 0, model.as_ptr());
        let albedo = pbr.map_or(material.albedo, |values| values.albedo);
        (api.uniform_4f)(program.u_albedo, albedo[0], albedo[1], albedo[2], albedo[3]);
        if let Some(values) = pbr {
            (api.uniform_1f)(program.u_metallic, values.metallic);
            (api.uniform_1f)(program.u_roughness, values.roughness);
            (api.uniform_3f)(
                program.u_emissive,
                values.emissive[0],
                values.emissive[1],
                values.emissive[2],
            );
            bind_pbr_texture_state(api, program, pbr_flags, pbr_textures);
            if let Some(grade) = color_grade {
                (api.uniform_1i)(program.u_grade_enabled, grade.enabled);
                (api.uniform_1f)(program.u_exposure_ev, grade.exposure_ev);
                (api.uniform_1i)(program.u_tone_map, grade.tone_map);
                (api.uniform_1f)(program.u_gamma, grade.gamma);
                (api.uniform_1f)(program.u_contrast, grade.contrast);
                (api.uniform_1f)(program.u_saturation, grade.saturation);
                (api.uniform_1f)(program.u_temperature, grade.temperature);
                (api.uniform_1f)(program.u_tint, grade.tint);
                (api.uniform_1f)(program.u_vignette, grade.vignette);
                (api.uniform_2f)(program.u_viewport, grade.viewport[0], grade.viewport[1]);
            }
        }
        if lit {
            let packed = pack_lighting(&self.lighting);
            (api.uniform_3f)(
                program.u_light_dir,
                packed.direction[0],
                packed.direction[1],
                packed.direction[2],
            );
            (api.uniform_3f)(
                program.u_light_color,
                packed.direction_color[0],
                packed.direction_color[1],
                packed.direction_color[2],
            );
            (api.uniform_3f)(
                program.u_ambient,
                packed.ambient[0],
                packed.ambient[1],
                packed.ambient[2],
            );
            (api.uniform_4fv)(
                program.u_point_pos,
                MAX_RENDER_POINT_LIGHTS as c_int,
                packed.point_positions.as_ptr(),
            );
            (api.uniform_4fv)(
                program.u_point_color,
                MAX_RENDER_POINT_LIGHTS as c_int,
                packed.point_colors.as_ptr(),
            );
            (api.uniform_1i)(program.u_point_light_count, packed.point_light_count);
        }
        if let Some(texture_id) = texture {
            glBindTexture(GL_TEXTURE_2D, texture_id);
            (api.uniform_1i)(program.u_texture, 0);
            (api.uniform_1i)(program.u_use_texture, 1);
        }
        Ok(())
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
        validate_pbr_texture_slots(material)?;
        let pbr_values = pbr_uniform_values(material)?;
        let pbr_textures = if pbr_values.is_some() {
            resolve_pbr_texture_bindings(material, |handle| self.resolve_texture_id(handle))?
        } else {
            PbrTextureBindings::default()
        };
        let pbr_flags = pbr_texture_flags(material.pbr_textures);
        let mesh_normals = mesh
            .normals()
            .filter(|normals| normals.len() == mesh.vertices.len());
        let has_normals = mesh.has_normals() && mesh_normals.is_some();
        let kind =
            select_indexed_shader_kind(pbr_values.is_some(), has_normals, texture.is_some())?;
        let (program, lit) = resolve_indexed_program(shaders, kind)?;
        let mut positions = Vec::with_capacity(mesh.vertices.len().saturating_mul(3));
        let mut uvs = Vec::with_capacity(mesh.vertices.len().saturating_mul(2));
        for vertex in &mesh.vertices {
            positions.extend_from_slice(&vertex.position);
            uvs.extend_from_slice(&vertex.uv);
        }
        let mut normals = Vec::new();
        if lit {
            let mesh_normals = mesh_normals
                .ok_or_else(|| "lit shader requires per-vertex mesh normals".to_string())?;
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
                ShaderDrawState {
                    lit,
                    pbr: pbr_values,
                    pbr_flags,
                    pbr_textures,
                },
            )?;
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
            let normal_location = if lit {
                let location = program.a_normal as u32;
                (api.enable_vertex_attrib_array)(location);
                (api.vertex_attrib_pointer)(location, 3, GL_FLOAT, 0, 0, normals.as_ptr().cast());
                Some(location)
            } else {
                None
            };
            glDrawElements(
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
            unbind_pbr_texture_bindings(api, pbr_textures);
            if texture.is_some() {
                glBindTexture(GL_TEXTURE_2D, 0);
            }
            (api.use_program)(0);
        }
        Ok(())
    }

    fn ensure_reflection_program(
        &mut self,
    ) -> Result<(ShaderApi, GlPlanarReflectionProgram), String> {
        if let Some(program) = self.reflection_program {
            let api = ShaderApi::load().ok_or_else(|| "shader API unavailable".to_string())?;
            return Ok((api, program));
        }
        if let Some(err) = &self.reflection_program_error {
            return Err(err.clone());
        }
        let api = ShaderApi::load()
            .ok_or_else(|| "OpenGL shader entry points are missing".to_string())?;
        match build_planar_reflection_program_report(&api) {
            Ok(program) => {
                self.reflection_program = Some(program);
                Ok((api, program))
            }
            Err(err) => {
                self.reflection_program_error = Some(err.clone());
                Err(err)
            }
        }
    }

    fn resolve_texture_id(&self, handle: ResourceHandle) -> Result<u32, String> {
        if let Some(&id) = self.textures.get(&handle) {
            return Ok(id);
        }
        if let Some(target) = self.render_targets.get(&handle) {
            if self.bound_target == Some(handle) {
                return Err(format!(
                    "render target handle {handle:?} is currently bound for drawing; cannot sample it as a texture"
                ));
            }
            return Ok(target.color_texture);
        }
        Err(format!("unknown texture/render target handle {handle:?}"))
    }

    /// Return cache counters for custom shader programs.
    pub fn custom_shader_cache_stats(&self) -> ShaderCacheStats {
        self.custom_shaders.stats()
    }

    /// Load a custom `ShaderProgram` source into the renderer.
    ///
    /// The program is compiled and linked, and its uniform locations are resolved
    /// from the program's reflection. Programs are cached by source key and reused
    /// across names/materials. Loading fails without partial mutation when the GL
    /// shader pipeline is unavailable, the source is invalid, the source name is
    /// already loaded, or the cache is full of referenced programs.
    pub fn load_custom_shader(&mut self, source: ShaderProgram) -> Result<(), String> {
        if self.shaders.is_none() {
            return Err("custom shaders require the GL shader pipeline".to_string());
        }
        if self.custom_shaders.contains_shader(&source.name) {
            return Err(format!("custom shader '{}' is already loaded", source.name));
        }
        let api = match &self.shaders {
            Some(state) => state.api,
            None => return Err("custom shaders require the GL shader pipeline".to_string()),
        };
        let key = source
            .cache_key()
            .map_err(|error| format!("custom shader '{}' is invalid: {error}", source.name))?;
        let deletes = self.custom_shaders.load_named(&source.name, key, || {
            build_custom_shader_program(&api, &source)
        })?;
        delete_custom_programs(&api, &deletes);
        Ok(())
    }

    /// Hot-reload a previously loaded custom shader source by name.
    ///
    /// If the source key is unchanged this is an idempotent no-op returning
    /// [`ReloadOutcome::Unchanged`]. Otherwise the new program is compiled and
    /// linked before any state changes; a compile/link error leaves the previous
    /// program loaded and working and returns a typed error. On success the name
    /// points at the new program and the previous program is deleted with
    /// `glDeleteProgram` once no other loaded shader name references it.
    pub fn reload_custom_shader(&mut self, source: ShaderProgram) -> Result<ReloadOutcome, String> {
        if self.shaders.is_none() {
            return Err("custom shaders require the GL shader pipeline".to_string());
        }
        if !self.custom_shaders.contains_shader(&source.name) {
            return Err(format!("custom shader '{}' is not loaded", source.name));
        }
        let api = match &self.shaders {
            Some(state) => state.api,
            None => return Err("custom shaders require the GL shader pipeline".to_string()),
        };
        let key = source
            .cache_key()
            .map_err(|error| format!("custom shader '{}' is invalid: {error}", source.name))?;
        let (outcome, deletes) = self.custom_shaders.reload_named(&source.name, key, || {
            build_custom_shader_program(&api, &source)
        })?;
        delete_custom_programs(&api, &deletes);
        Ok(outcome)
    }

    /// Upload a [`MaterialDesc`] bound to a custom shader source.
    ///
    /// The source is validated and reflected, the material is resolved into a
    /// [`MaterialBindings`] plan via [`resolve_material_bindings`], the custom
    /// program is loaded or reused from the cache, the plan is validated against
    /// the compiled program (uniform locations, supported value kinds, texture
    /// slots) and then installed. The handle is recorded only after validation
    /// and installation succeed; failures release any newly compiled program and
    /// leave no partially loaded shader or material behind. When the GL shader
    /// pipeline is unavailable, this returns an error and the caller must fall
    /// back to the standard `Material` path.
    pub fn upload_custom_material(
        &mut self,
        handle: ResourceHandle,
        source: ShaderProgram,
        material: MaterialDesc,
        texture_slot_ids: &BTreeMap<String, u32>,
    ) -> Result<(), String> {
        if self.shaders.is_none() {
            return Err("custom materials require the GL shader pipeline".to_string());
        }
        if self.custom_shaders.material_names.contains_key(&handle) {
            return Err("material handle is already uploaded".to_string());
        }
        // Validate the source and resolve the material against its reflection.
        let reflection = source
            .reflect()
            .map_err(|error| format!("custom shader '{}' is invalid: {error}", source.name))?;
        let bindings =
            resolve_material_bindings(&reflection, &material).map_err(|error| error.to_string())?;
        let api = match &self.shaders {
            Some(state) => state.api,
            None => return Err("custom materials require the GL shader pipeline".to_string()),
        };
        let key =
            if self.custom_shaders.shader_key(&source.name).is_some() {
                None
            } else {
                Some(source.cache_key().map_err(|error| {
                    format!("custom shader '{}' is invalid: {error}", source.name)
                })?)
            };
        let deletes = self.custom_shaders.upload_material(
            handle,
            &source.name,
            key,
            || build_custom_shader_program(&api, &source),
            |program| {
                validate_custom_program_bindings(program, &bindings, texture_slot_ids)?;
                // SAFETY: the plan was validated and the GL context is current on
                // this thread.
                unsafe { install_custom_material(&api, program, &bindings, texture_slot_ids) }
            },
            |program_id| {
                // SAFETY: the freshly compiled program was never stored or shared, and
                // the GL context is current on this thread.
                unsafe {
                    (api.use_program)(0);
                    (api.delete_program)(program_id);
                }
            },
        )?;
        delete_custom_programs(&api, &deletes);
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
        let shader_api = self.shaders.as_ref().map(|state| state.api);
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
        if let Some(program) = self.reflection_program.take() {
            if let Some(api) = ShaderApi::load() {
                // SAFETY: program belongs to current context and is deleted once.
                unsafe {
                    (api.use_program)(0);
                    (api.delete_program)(program.program);
                }
            }
        }
        self.reflection_program_error = None;
        let custom_programs = self.custom_shaders.clear();
        if !custom_programs.is_empty() {
            if let Some(api) = shader_api.or_else(ShaderApi::load) {
                // SAFETY: every custom program handle belongs to the current context
                // and is removed from the cache before deletion, so it is deleted once.
                unsafe {
                    for program in custom_programs {
                        (api.use_program)(0);
                        (api.delete_program)(program);
                    }
                }
            }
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
        self.skinned_meshes.clear();
        self.palettes.clear();
        self.particle_batches.clear();
        self.textures.clear();
        self.materials.clear();
        self.render_targets.clear();
    }

    fn ensure_particle_quad_vbo(&mut self, inst: &ParticleInstancingApi) -> Result<u32, String> {
        const QUAD_CORNERS: [f32; 12] = [
            -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
        ];
        if self.particle_quad_vbo != 0 {
            return Ok(self.particle_quad_vbo);
        }
        let mut id: u32 = 0;
        // SAFETY: GL context is current; id points to writable stack storage.
        unsafe {
            (inst.gen_buffers)(1, std::ptr::addr_of_mut!(id));
        }
        if id == 0 {
            return Err("glGenBuffers returned 0 for particle quad VBO".into());
        }
        let bytes = (QUAD_CORNERS.len() * std::mem::size_of::<f32>()) as isize;
        // SAFETY: buffer is bound to a valid GL_ARRAY_BUFFER target on the current context;
        // data pointer/size match QUAD_CORNERS.
        unsafe {
            (inst.bind_buffer)(GL_ARRAY_BUFFER, id);
            (inst.buffer_data)(
                GL_ARRAY_BUFFER,
                bytes,
                QUAD_CORNERS.as_ptr().cast::<c_void>(),
                GL_STATIC_DRAW,
            );
            (inst.bind_buffer)(GL_ARRAY_BUFFER, 0);
        }
        self.particle_quad_vbo = id;
        Ok(id)
    }

    fn ensure_particle_instance_vbo(
        &mut self,
        inst: &ParticleInstancingApi,
        min_capacity_instances: usize,
    ) -> Result<u32, String> {
        if self.particle_instance_vbo != 0
            && self.particle_instance_capacity >= min_capacity_instances
        {
            return Ok(self.particle_instance_vbo);
        }
        let new_capacity = min_capacity_instances.max(1);
        let bytes = new_capacity
            .checked_mul(PARTICLE_INSTANCE_ATTR_FLOATS)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "particle instance VBO size overflow".to_string())?
            as isize;
        if self.particle_instance_vbo == 0 {
            let mut id: u32 = 0;
            // SAFETY: GL context is current; id points to writable stack storage.
            unsafe {
                (inst.gen_buffers)(1, std::ptr::addr_of_mut!(id));
            }
            if id == 0 {
                return Err("glGenBuffers returned 0 for particle instance VBO".into());
            }
            self.particle_instance_vbo = id;
        }
        // SAFETY: buffer id is valid on the current context; allocating with null data
        // reserves capacity without reading from user memory.
        unsafe {
            (inst.bind_buffer)(GL_ARRAY_BUFFER, self.particle_instance_vbo);
            (inst.buffer_data)(GL_ARRAY_BUFFER, bytes, std::ptr::null(), GL_DYNAMIC_DRAW);
            (inst.bind_buffer)(GL_ARRAY_BUFFER, 0);
        }
        self.particle_instance_capacity = new_capacity;
        // Keep scratch in sync with GPU capacity to avoid draw-path allocations.
        let scratch_floats = new_capacity * PARTICLE_INSTANCE_ATTR_FLOATS;
        if self.particle_upload_scratch.len() < scratch_floats {
            self.particle_upload_scratch.resize(scratch_floats, 0.0);
        }
        Ok(self.particle_instance_vbo)
    }

    #[allow(clippy::too_many_lines)] // Exhaustive schema/GL command dispatch kept linear with strict validation order.
    fn draw_particle_instances_prepared(
        &mut self,
        params: ParticleDrawParams<'_>,
    ) -> Result<ParticleGpuStats, String> {
        let ParticleDrawParams {
            view,
            projection,
            model,
            albedo,
            texture,
            additive,
            instance_count,
        } = params;
        let inst = self.particle_instancing.ok_or_else(|| {
            "particle instancing is unavailable: required GL instancing entry points are missing"
                .to_string()
        })?;
        let (api, program) = {
            let shaders = self
                .shaders
                .as_ref()
                .ok_or_else(|| "shader pipeline is unavailable".to_string())?;
            let program = if texture.is_some() {
                shaders.particle_textured
            } else {
                shaders.particle_untextured
            }
            .ok_or_else(|| "particle shader programs are unavailable".to_string())?;
            (shaders.api, program)
        };

        if instance_count == 0 {
            return Ok(ParticleGpuStats {
                instance_count: 0,
                draw_calls: 0,
                uploaded_bytes: 0,
            });
        }

        let used_floats = instance_count
            .checked_mul(PARTICLE_INSTANCE_ATTR_FLOATS)
            .ok_or_else(|| "particle instance buffer size overflow".to_string())?;
        if self.particle_upload_scratch.len() < used_floats {
            return Err("particle upload scratch is smaller than prepared instance data".into());
        }
        let quad_vbo = self.ensure_particle_quad_vbo(&inst)?;
        let instance_vbo = self.ensure_particle_instance_vbo(&inst, instance_count)?;
        let uploaded_bytes = used_floats * std::mem::size_of::<f32>();
        let upload_bytes_isize = isize::try_from(uploaded_bytes)
            .map_err(|_| "particle upload size overflow".to_string())?;
        // SAFETY: context is current; buffers/program/locations are valid; sizes come from
        // validated instance data.
        unsafe {
            (inst.bind_buffer)(GL_ARRAY_BUFFER, instance_vbo);
            (inst.buffer_sub_data)(
                GL_ARRAY_BUFFER,
                0,
                upload_bytes_isize,
                self.particle_upload_scratch.as_ptr().cast::<c_void>(),
            );

            (api.use_program)(program.program);
            (api.uniform_matrix_4fv)(program.u_projection, 1, 0, projection.as_ptr());
            (api.uniform_matrix_4fv)(program.u_view, 1, 0, view.as_ptr());
            (api.uniform_matrix_4fv)(program.u_model, 1, 0, model.as_ptr());
            (api.uniform_4f)(program.u_albedo, albedo[0], albedo[1], albedo[2], albedo[3]);
            if let Some(texture_id) = texture {
                glBindTexture(GL_TEXTURE_2D, texture_id);
                (api.uniform_1i)(program.u_texture, 0);
                (api.uniform_1i)(program.u_use_texture, 1);
            } else if program.u_texture >= 0 {
                glBindTexture(GL_TEXTURE_2D, 0);
                (api.uniform_1i)(program.u_texture, 0);
                (api.uniform_1i)(program.u_use_texture, 0);
            }

            glEnable(GL_BLEND);
            glBlendFunc(
                GL_SRC_ALPHA,
                if additive {
                    GL_ONE
                } else {
                    GL_ONE_MINUS_SRC_ALPHA
                },
            );
            glDepthMask(0); // GL_FALSE

            let stride = (PARTICLE_INSTANCE_ATTR_FLOATS * std::mem::size_of::<f32>()) as c_int;

            // Per-vertex quad corners (divisor 0).
            (inst.bind_buffer)(GL_ARRAY_BUFFER, quad_vbo);
            let corner_loc = program.a_corner as u32;
            (api.enable_vertex_attrib_array)(corner_loc);
            (api.vertex_attrib_pointer)(
                corner_loc,
                2,
                GL_FLOAT,
                0,
                (2 * std::mem::size_of::<f32>()) as c_int,
                std::ptr::null(),
            );
            (inst.vertex_attrib_divisor)(corner_loc, 0);

            // Per-instance attributes (divisor 1).
            (inst.bind_buffer)(GL_ARRAY_BUFFER, instance_vbo);
            let center_loc = program.a_center as u32;
            let color_loc = program.a_color as u32;
            let params_loc = program.a_params as u32;
            (api.enable_vertex_attrib_array)(center_loc);
            (api.vertex_attrib_pointer)(center_loc, 3, GL_FLOAT, 0, stride, std::ptr::null());
            (inst.vertex_attrib_divisor)(center_loc, 1);

            (api.enable_vertex_attrib_array)(color_loc);
            (api.vertex_attrib_pointer)(
                color_loc,
                4,
                GL_FLOAT,
                0,
                stride,
                (3 * std::mem::size_of::<f32>()) as usize as *const c_void,
            );
            (inst.vertex_attrib_divisor)(color_loc, 1);

            (api.enable_vertex_attrib_array)(params_loc);
            (api.vertex_attrib_pointer)(
                params_loc,
                3,
                GL_FLOAT,
                0,
                stride,
                (7 * std::mem::size_of::<f32>()) as usize as *const c_void,
            );
            (inst.vertex_attrib_divisor)(params_loc, 1);

            let draw_count = c_int::try_from(instance_count)
                .map_err(|_| "particle instance count is too large".to_string())?;
            (inst.draw_arrays_instanced)(GL_TRIANGLES, 0, 6, draw_count);

            // Restore attrib divisors/bindings so later non-instanced draws are unaffected.
            (inst.vertex_attrib_divisor)(center_loc, 0);
            (inst.vertex_attrib_divisor)(color_loc, 0);
            (inst.vertex_attrib_divisor)(params_loc, 0);
            (api.disable_vertex_attrib_array)(params_loc);
            (api.disable_vertex_attrib_array)(color_loc);
            (api.disable_vertex_attrib_array)(center_loc);
            (api.disable_vertex_attrib_array)(corner_loc);
            (inst.bind_buffer)(GL_ARRAY_BUFFER, 0);

            glDepthMask(1); // GL_TRUE
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDisable(GL_BLEND);
            if texture.is_some() {
                glBindTexture(GL_TEXTURE_2D, 0);
            }
            (api.use_program)(0);
        }

        Ok(ParticleGpuStats {
            instance_count,
            draw_calls: 1,
            uploaded_bytes,
        })
    }

    /// Draw billboard particles directly with GPU instancing (GL path).
    ///
    /// Validates instances, uploads per-instance attributes into a reusable GPU buffer,
    /// issues one instanced draw call, and returns draw statistics. No per-draw heap
    /// allocations are performed when the existing instance buffer capacity is sufficient.
    /// Errors leave GL program/buffer bindings in a cleaned-up state.
    pub fn render_particles(
        &mut self,
        view: &Mat4,
        projection: &Mat4,
        instances: &[ParticleInstance],
    ) -> Result<ParticleGpuStats, String> {
        let instance_count = instances.len();
        if instance_count == 0 {
            // Keep the explicit no-op contract.
            return Ok(ParticleGpuStats {
                instance_count: 0,
                draw_calls: 0,
                uploaded_bytes: 0,
            });
        }
        let used_floats = instance_count
            .checked_mul(PARTICLE_INSTANCE_ATTR_FLOATS)
            .ok_or_else(|| "particle instance buffer size overflow".to_string())?;
        if self.particle_upload_scratch.len() < used_floats {
            self.particle_upload_scratch.resize(used_floats, 0.0);
        }
        // Transactional validation+fill into reusable scratch.
        let _ = fill_particle_instance_attributes(
            &mut self.particle_upload_scratch[..used_floats],
            instances,
        )?;
        let model = identity();
        self.draw_particle_instances_prepared(ParticleDrawParams {
            view,
            projection,
            model: &model,
            albedo: [1.0, 1.0, 1.0, 1.0],
            texture: None,
            additive: false,
            instance_count,
        })
    }
}

impl Renderer for GlRenderer {
    fn backend_info(&self) -> Option<String> {
        Some(self.backend_info.clone())
    }

    fn framebuffer_size(&self) -> [u32; 2] {
        self.viewport
    }

    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        if viewport[0] == 0 || viewport[1] == 0 {
            return Err("viewport dimensions must be nonzero".into());
        }
        if c_int::try_from(viewport[0]).is_err() || c_int::try_from(viewport[1]).is_err() {
            return Err("viewport dimensions are too large".into());
        }
        self.viewport = viewport;
        self.grade_viewport = viewport;
        self.bind_default_target();
        // SAFETY: the owning platform context is current for this thread.
        unsafe {
            glDisable(GL_SCISSOR_TEST);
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
                    DrawCommand::SetLighting(ref lighting) => {
                        lighting
                            .validate()
                            .map_err(|error| format!("invalid lighting: {error}"))?;
                        self.lighting = **lighting;
                    }
                    DrawCommand::SetColorGrade(ref settings) => {
                        self.color_grade
                            .set(settings)
                            .map_err(|error| format!("invalid color grade: {error}"))?;
                    }
                    DrawCommand::ClearColorGrade => {
                        self.color_grade.clear();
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
                        self.grade_viewport = [width, height];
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
                            Some(handle) => Some(self.resolve_texture_id(handle)?),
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
                            if material_data.pbr.is_some() {
                                return Err(
                                    "PBR material requires the OpenGL shader pipeline".to_string()
                                );
                            }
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
                    DrawCommand::DrawSkinned {
                        mesh,
                        material,
                        model,
                        index_count,
                        palette,
                    } => {
                        let mesh_data = self
                            .skinned_meshes
                            .get(&mesh)
                            .ok_or_else(|| format!("unknown skinned mesh handle {mesh:?}"))?;
                        let material_data = self
                            .materials
                            .get(&material)
                            .ok_or_else(|| format!("unknown material handle {material:?}"))?;
                        let palette_data = self
                            .palettes
                            .get(&palette)
                            .ok_or_else(|| format!("unknown skinned palette handle {palette:?}"))?;
                        let count = index_count as usize;
                        if count == 0 || count > mesh_data.indices.len() {
                            return Err("draw index count is out of range".into());
                        }
                        validate_pbr_texture_slots(material_data)?;
                        let pbr_values = pbr_uniform_values(material_data)?;
                        if usize::from(mesh_data.max_joint_used) >= palette_data.joint_count {
                            return Err(format!(
                                "skinned palette has {} joints but mesh uses joint {}",
                                palette_data.joint_count, mesh_data.max_joint_used
                            ));
                        }
                        let texture = match material_data.texture {
                            Some(handle) => Some(self.resolve_texture_id(handle)?),
                            None => None,
                        };
                        let pbr_textures = if pbr_values.is_some() {
                            resolve_pbr_texture_bindings(material_data, |handle| {
                                self.resolve_texture_id(handle)
                            })?
                        } else {
                            PbrTextureBindings::default()
                        };
                        let pbr_flags = pbr_texture_flags(material_data.pbr_textures);
                        if self.shaders.is_none() {
                            if pbr_values.is_some() {
                                return Err(
                                    "PBR material requires the OpenGL shader pipeline".to_string()
                                );
                            }
                            // Fixed-function fallback: CPU-skin the mesh so characters and
                            // animations still render on OpenGL 1.x/software contexts.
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
                                let vertex = index as usize;
                                let position = skin_vertex_cpu(mesh_data, palette_data, vertex);
                                let uv_base = vertex.saturating_mul(2);
                                let u = mesh_data.uvs.get(uv_base).copied().unwrap_or(0.0);
                                let v = mesh_data.uvs.get(uv_base + 1).copied().unwrap_or(0.0);
                                glTexCoord2f(u, v);
                                glVertex3f(position[0], position[1], position[2]);
                            }
                            glEnd();
                            if texture.is_some() {
                                glBindTexture(GL_TEXTURE_2D, 0);
                            }
                            continue;
                        }
                        let shaders = self
                            .shaders
                            .as_ref()
                            .ok_or_else(|| "shader pipeline is unavailable".to_string())?;
                        let pbr_skinned = pbr_values.is_some();
                        let textured_skinned = texture.is_some();
                        let (dq_program, matrix_program, dq_error, matrix_error) = if pbr_skinned {
                            (
                                if textured_skinned {
                                    shaders.pbr_skinned_dq_textured.as_ref()
                                } else {
                                    shaders.pbr_skinned_dq_untextured.as_ref()
                                },
                                if textured_skinned {
                                    shaders.pbr_skinned_textured.as_ref()
                                } else {
                                    shaders.pbr_skinned_untextured.as_ref()
                                },
                                shaders.pbr_skinned_dq_error.as_deref(),
                                shaders.pbr_skinned_error.as_deref(),
                            )
                        } else {
                            (
                                if textured_skinned {
                                    shaders.skinned_dq_textured.as_ref()
                                } else {
                                    shaders.skinned_dq_untextured.as_ref()
                                },
                                if textured_skinned {
                                    shaders.skinned_textured.as_ref()
                                } else {
                                    shaders.skinned_untextured.as_ref()
                                },
                                shaders.skinned_dq_error.as_deref(),
                                shaders.skinned_error.as_deref(),
                            )
                        };
                        let (program, use_dq) = select_skinned_program(
                            dq_program,
                            matrix_program,
                            dq_error,
                            matrix_error,
                            pbr_skinned,
                        )?;
                        let api = &shaders.api;
                        let draw_count = c_int::try_from(count)
                            .map_err(|_| "draw index count is too large".to_string())?;
                        let joint_count = c_int::try_from(palette_data.joint_count)
                            .map_err(|_| "skinned palette joint count is too large".to_string())?;
                        self.bind_shader_draw_state(
                            api,
                            program,
                            material_data,
                            &model,
                            texture,
                            ShaderDrawState {
                                lit: true,
                                pbr: pbr_values,
                                pbr_flags,
                                pbr_textures,
                            },
                        )?;
                        if use_dq {
                            (api.uniform_4fv)(
                                program.u_bone_real,
                                joint_count,
                                palette_data.dq_real.as_ptr(),
                            );
                            (api.uniform_4fv)(
                                program.u_bone_dual,
                                joint_count,
                                palette_data.dq_dual.as_ptr(),
                            );
                        } else {
                            (api.uniform_matrix_4fv)(
                                program.u_bone,
                                joint_count,
                                0,
                                palette_data.matrices.as_ptr(),
                            );
                        }
                        let position_location = program.a_position as u32;
                        let normal_location = program.a_normal as u32;
                        let joints_location = program.a_joints as u32;
                        let weights_location = program.a_weights as u32;
                        let joints2_location = program.a_joints2 as u32;
                        let weights2_location = program.a_weights2 as u32;
                        (api.enable_vertex_attrib_array)(position_location);
                        (api.vertex_attrib_pointer)(
                            position_location,
                            3,
                            GL_FLOAT,
                            0,
                            0,
                            mesh_data.positions.as_ptr().cast::<c_void>(),
                        );
                        (api.enable_vertex_attrib_array)(normal_location);
                        (api.vertex_attrib_pointer)(
                            normal_location,
                            3,
                            GL_FLOAT,
                            0,
                            0,
                            mesh_data.normals.as_ptr().cast::<c_void>(),
                        );
                        (api.enable_vertex_attrib_array)(joints_location);
                        (api.vertex_attrib_pointer)(
                            joints_location,
                            4,
                            GL_FLOAT,
                            0,
                            0,
                            mesh_data.joints0.as_ptr().cast::<c_void>(),
                        );
                        (api.enable_vertex_attrib_array)(weights_location);
                        (api.vertex_attrib_pointer)(
                            weights_location,
                            4,
                            GL_FLOAT,
                            0,
                            0,
                            mesh_data.weights0.as_ptr().cast::<c_void>(),
                        );
                        (api.enable_vertex_attrib_array)(joints2_location);
                        (api.vertex_attrib_pointer)(
                            joints2_location,
                            4,
                            GL_FLOAT,
                            0,
                            0,
                            mesh_data.joints1.as_ptr().cast::<c_void>(),
                        );
                        (api.enable_vertex_attrib_array)(weights2_location);
                        (api.vertex_attrib_pointer)(
                            weights2_location,
                            4,
                            GL_FLOAT,
                            0,
                            0,
                            mesh_data.weights1.as_ptr().cast::<c_void>(),
                        );
                        let uv_location = if program.a_uv >= 0 {
                            let location = program.a_uv as u32;
                            (api.enable_vertex_attrib_array)(location);
                            (api.vertex_attrib_pointer)(
                                location,
                                2,
                                GL_FLOAT,
                                0,
                                0,
                                mesh_data.uvs.as_ptr().cast::<c_void>(),
                            );
                            Some(location)
                        } else {
                            None
                        };
                        glDrawElements(
                            GL_TRIANGLES,
                            draw_count,
                            GL_UNSIGNED_INT,
                            mesh_data.indices.as_ptr().cast::<c_void>(),
                        );
                        if let Some(location) = uv_location {
                            (api.disable_vertex_attrib_array)(location);
                        }
                        (api.disable_vertex_attrib_array)(weights2_location);
                        (api.disable_vertex_attrib_array)(joints2_location);
                        (api.disable_vertex_attrib_array)(weights_location);
                        (api.disable_vertex_attrib_array)(joints_location);
                        (api.disable_vertex_attrib_array)(normal_location);
                        (api.disable_vertex_attrib_array)(position_location);
                        unbind_pbr_texture_bindings(api, pbr_textures);
                        if texture.is_some() {
                            glBindTexture(GL_TEXTURE_2D, 0);
                        }
                        (api.use_program)(0);
                    }
                    DrawCommand::DrawPlanarReflection {
                        mesh,
                        material,
                        model,
                        index_count,
                        reflection_texture,
                        reflection_view_projection,
                        clip_plane,
                        params,
                    } => {
                        params
                            .validate()
                            .map_err(|error| format!("invalid reflection params: {error}"))?;
                        if !clip_plane.iter().all(|v| v.is_finite()) {
                            return Err("reflection clip plane must be finite".into());
                        }
                        let normal_len = (clip_plane[0] * clip_plane[0]
                            + clip_plane[1] * clip_plane[1]
                            + clip_plane[2] * clip_plane[2])
                            .sqrt();
                        if !normal_len.is_finite() || normal_len <= f32::EPSILON {
                            return Err("reflection clip plane normal must be non-zero".into());
                        }
                        let reflection_tex_id = self.resolve_texture_id(reflection_texture)?;
                        if self.shaders.is_none() {
                            // Fixed-function fallback: draw the water surface with the
                            // reflection texture (non-projective) instead of failing.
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
                            if let Some(mat_tex) = material_data.texture {
                                let _ = self.resolve_texture_id(mat_tex)?;
                            }
                            glMatrixMode(GL_PROJECTION);
                            glLoadMatrixf(self.projection.as_ptr());
                            glMatrixMode(GL_MODELVIEW);
                            glLoadMatrixf(self.view.as_ptr());
                            glMultMatrixf(model.as_ptr());
                            glColor4f(
                                material_data.albedo[0] * params.tint[0],
                                material_data.albedo[1] * params.tint[1],
                                material_data.albedo[2] * params.tint[2],
                                material_data.albedo[3] * params.tint[3],
                            );
                            glEnable(GL_TEXTURE_2D);
                            glBindTexture(GL_TEXTURE_2D, reflection_tex_id);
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
                            glDisable(GL_TEXTURE_2D);
                            continue;
                        }
                        let (api, program) = self.ensure_reflection_program()?;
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
                        if let Some(mat_tex) = material_data.texture {
                            // Validate material texture exists; actual binding is not used by this shader.
                            let _ = self.resolve_texture_id(mat_tex)?;
                        }
                        let mut positions =
                            Vec::with_capacity(mesh_data.vertices.len().saturating_mul(3));
                        let mut uvs =
                            Vec::with_capacity(mesh_data.vertices.len().saturating_mul(2));
                        let mut normals =
                            Vec::with_capacity(mesh_data.vertices.len().saturating_mul(3));
                        let mesh_normals = mesh_data
                            .normals()
                            .filter(|n| n.len() == mesh_data.vertices.len());
                        for (i, vertex) in mesh_data.vertices.iter().enumerate() {
                            positions.extend_from_slice(&vertex.position);
                            uvs.extend_from_slice(&vertex.uv);
                            let n = mesh_normals
                                .and_then(|ns| ns.get(i).copied())
                                .unwrap_or([0.0, 1.0, 0.0]);
                            normals.extend_from_slice(&n);
                        }
                        let draw_count = c_int::try_from(count)
                            .map_err(|_| "draw index count is too large".to_string())?;
                        (api.use_program)(program.program);
                        (api.uniform_matrix_4fv)(
                            program.u_projection,
                            1,
                            0,
                            self.projection.as_ptr(),
                        );
                        (api.uniform_matrix_4fv)(program.u_view, 1, 0, self.view.as_ptr());
                        (api.uniform_matrix_4fv)(program.u_model, 1, 0, model.as_ptr());
                        (api.uniform_matrix_4fv)(
                            program.u_reflection_vp,
                            1,
                            0,
                            reflection_view_projection.as_ptr(),
                        );
                        (api.uniform_4f)(
                            program.u_albedo,
                            material_data.albedo[0],
                            material_data.albedo[1],
                            material_data.albedo[2],
                            material_data.albedo[3],
                        );
                        (api.uniform_4f)(
                            program.u_tint,
                            params.tint[0],
                            params.tint[1],
                            params.tint[2],
                            params.tint[3],
                        );
                        (api.uniform_4f)(
                            program.u_clip_plane,
                            clip_plane[0],
                            clip_plane[1],
                            clip_plane[2],
                            clip_plane[3],
                        );
                        (api.uniform_4f)(
                            program.u_params,
                            params.distortion,
                            params.distortion_phase,
                            params.fresnel,
                            0.0,
                        );
                        glBindTexture(GL_TEXTURE_2D, reflection_tex_id);
                        (api.uniform_1i)(program.u_reflection_texture, 0);

                        let pos_loc = program.a_position as u32;
                        let uv_loc = program.a_uv as u32;
                        let nrm_loc = program.a_normal as u32;
                        (api.enable_vertex_attrib_array)(pos_loc);
                        (api.vertex_attrib_pointer)(
                            pos_loc,
                            3,
                            GL_FLOAT,
                            0,
                            0,
                            positions.as_ptr().cast(),
                        );
                        (api.enable_vertex_attrib_array)(uv_loc);
                        (api.vertex_attrib_pointer)(uv_loc, 2, GL_FLOAT, 0, 0, uvs.as_ptr().cast());
                        (api.enable_vertex_attrib_array)(nrm_loc);
                        (api.vertex_attrib_pointer)(
                            nrm_loc,
                            3,
                            GL_FLOAT,
                            0,
                            0,
                            normals.as_ptr().cast(),
                        );
                        glDrawElements(
                            GL_TRIANGLES,
                            draw_count,
                            GL_UNSIGNED_INT,
                            mesh_data.indices.as_ptr().cast::<c_void>(),
                        );
                        (api.disable_vertex_attrib_array)(nrm_loc);
                        (api.disable_vertex_attrib_array)(uv_loc);
                        (api.disable_vertex_attrib_array)(pos_loc);
                        glBindTexture(GL_TEXTURE_2D, 0);
                        (api.use_program)(0);
                    }
                    DrawCommand::DrawParticles {
                        buffer,
                        material,
                        model,
                        count,
                        additive,
                    } => {
                        let batch = self
                            .particle_batches
                            .get(&buffer)
                            .ok_or_else(|| format!("unknown particle batch handle {buffer:?}"))?;
                        let material_data = self
                            .materials
                            .get(&material)
                            .ok_or_else(|| format!("unknown material handle {material:?}"))?;
                        let requested = count as usize;
                        if requested > batch.count {
                            return Err(format!(
                                "particle draw count {requested} exceeds uploaded particle count {}",
                                batch.count
                            ));
                        }
                        if requested == 0 {
                            // Explicit no-op draw: accepted by command buffer, no GL state changes.
                        } else if self.shaders.is_none() {
                            // Fixed-function contexts cannot draw the GLSL billboard
                            // particle pipeline; skip particles rather than aborting.
                        } else {
                            let texture = match material_data.texture {
                                Some(handle) => {
                                    Some(*self.textures.get(&handle).ok_or_else(|| {
                                        format!("unknown texture handle {handle:?}")
                                    })?)
                                }
                                None => None,
                            };
                            let used_floats = requested * PARTICLE_INSTANCE_ATTR_FLOATS;
                            if self.particle_upload_scratch.len() < used_floats {
                                self.particle_upload_scratch.resize(used_floats, 0.0);
                            }
                            self.particle_upload_scratch[..used_floats]
                                .copy_from_slice(&batch.instance_floats[..used_floats]);
                            let albedo = material_data.albedo;
                            let model_m = model;
                            let view = self.view;
                            let projection = self.projection;
                            let _ = self.draw_particle_instances_prepared(ParticleDrawParams {
                                view: &view,
                                projection: &projection,
                                model: &model_m,
                                albedo,
                                texture,
                                additive,
                                instance_count: requested,
                            })?;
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
        let physical = ui_physical_viewport(self.viewport, viewport);
        render_ui_batches(list, atlases, viewport, physical, api, program)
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

    fn upload_skinned_mesh(
        &mut self,
        handle: ResourceHandle,
        mesh: &MeshAsset,
        weights: &[SkinWeights],
    ) -> Result<(), String> {
        if self.skinned_meshes.contains_key(&handle) {
            return Err("skinned mesh handle is already uploaded".into());
        }
        let data = build_skinned_mesh_data(mesh, weights)?;
        self.skinned_meshes.insert(handle, data);
        Ok(())
    }

    fn upload_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[Motor],
    ) -> Result<(), String> {
        if self.palettes.contains_key(&handle) {
            return Err("skinned palette handle is already uploaded".into());
        }
        let joint_count = palette.len();
        let matrices = palette_motor_to_matrices(palette)?;
        let (dq_real, dq_dual) = palette_motor_to_dq(palette)?;
        self.palettes.insert(
            handle,
            PaletteData {
                matrices,
                dq_real,
                dq_dual,
                joint_count,
            },
        );
        Ok(())
    }

    fn update_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[Motor],
    ) -> Result<(), String> {
        let data = self
            .palettes
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown skinned palette handle {handle:?}"))?;
        if palette.len() != data.joint_count {
            return Err(format!(
                "skinned palette update joint count {} does not match uploaded joint count {}",
                palette.len(),
                data.joint_count
            ));
        }
        write_palette_matrices(palette, &mut data.matrices)?;
        write_palette_dq(palette, &mut data.dq_real, &mut data.dq_dual)
    }

    fn update_skinned_mesh_vertices(
        &mut self,
        handle: ResourceHandle,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
    ) -> Result<(), String> {
        let data = self
            .skinned_meshes
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown skinned mesh handle {handle:?}"))?;
        let vertex_count = data.positions.len() / 3;
        update_skinned_mesh_vertex_buffers(
            vertex_count,
            &mut data.positions,
            &mut data.normals,
            positions,
            normals,
        )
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
            // Deterministic nearest-neighbour sampling matches the software/headless
            // renderer and the baseline texture contract.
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
        validate_pbr_texture_slots(material)?;
        let textured = material.texture.is_some();
        if pbr_uniform_values(material)?.is_some() {
            let Some(shaders) = self.shaders.as_ref() else {
                return Err("PBR material requires the OpenGL shader pipeline".to_string());
            };
            let available = if textured {
                shaders.pbr_textured.is_some()
            } else {
                shaders.pbr_untextured.is_some()
            };
            if !available {
                return Err(pbr_program_unavailable_error(
                    textured,
                    shaders.pbr_error.as_deref(),
                ));
            }
        }
        if let Some(texture) = material.texture {
            if !self.textures.contains_key(&texture) && !self.render_targets.contains_key(&texture)
            {
                return Err("material references an unuploaded texture or render target".into());
            }
        }
        validate_pbr_texture_handles(material, |handle| {
            self.textures.contains_key(&handle) || self.render_targets.contains_key(&handle)
        })?;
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

    fn upload_particle_batch(
        &mut self,
        handle: ResourceHandle,
        capacity: usize,
    ) -> Result<(), String> {
        validate_particle_batch_capacity(capacity)?;
        if self.particle_batches.contains_key(&handle) {
            return Err("particle batch handle is already uploaded".into());
        }
        self.particle_batches.insert(
            handle,
            GlParticleBatch {
                capacity,
                count: 0,
                instance_floats: vec![0.0_f32; capacity * PARTICLE_INSTANCE_ATTR_FLOATS],
            },
        );
        Ok(())
    }

    fn update_particle_batch(
        &mut self,
        handle: ResourceHandle,
        particles: &[ParticleInstance],
    ) -> Result<(), String> {
        let batch = self
            .particle_batches
            .get_mut(&handle)
            .ok_or_else(|| format!("unknown particle batch handle {handle:?}"))?;
        if particles.len() > batch.capacity {
            return Err(format!(
                "particle batch update has {} particles but capacity is {}",
                particles.len(),
                batch.capacity
            ));
        }
        let used_floats = particles.len() * PARTICLE_INSTANCE_ATTR_FLOATS;
        // Validate+fill transactionally into the existing buffer prefix.
        // fill_particle_instance_attributes validates before any write.
        fill_particle_instance_attributes(&mut batch.instance_floats[..used_floats], particles)?;
        // Count gates the draw range; stale tail is intentionally left untouched.
        batch.count = particles.len();
        Ok(())
    }

    fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
        let mesh = self.meshes.remove(&handle).is_some();
        let skinned_mesh = self.skinned_meshes.remove(&handle).is_some();
        let palette = self.palettes.remove(&handle).is_some();
        let particle_batch = self.particle_batches.remove(&handle).is_some();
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
        if mesh
            || skinned_mesh
            || palette
            || particle_batch
            || material
            || texture.is_some()
            || render_target.is_some()
        {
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

impl Drop for GlRenderer {
    fn drop(&mut self) {
        if let Some(inst) = self.particle_instancing {
            // SAFETY: best-effort cleanup; valid only when the owning GL context is
            // still current on this thread (the normal case for in-process use).
            unsafe {
                if self.particle_instance_vbo != 0 {
                    (inst.delete_buffers)(1, &self.particle_instance_vbo);
                    self.particle_instance_vbo = 0;
                    self.particle_instance_capacity = 0;
                }
                if self.particle_quad_vbo != 0 {
                    (inst.delete_buffers)(1, &self.particle_quad_vbo);
                    self.particle_quad_vbo = 0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{MaterialBindings, MaterialTextureBinding, MaterialUniformBinding};
    use crate::resource::ResourceArena;
    use crate::shader::ShaderUniformKind;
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
    fn scaled_scissor_maps_logical_1080p_to_physical_1440p() {
        let logical = [1920, 1080];
        let physical = [2560, 1440];
        assert_eq!(
            ui_scissor_rect_scaled(clip(0.0, 0.0, 1920.0, 1080.0), logical, physical),
            Some(GlScissor {
                x: 0,
                y: 0,
                width: 2560,
                height: 1440,
            })
        );
        // Top-left quadrant maps to top-left physical quadrant (OpenGL y is flipped).
        assert_eq!(
            ui_scissor_rect_scaled(clip(0.0, 0.0, 960.0, 540.0), logical, physical),
            Some(GlScissor {
                x: 0,
                y: 720,
                width: 1280,
                height: 720,
            })
        );
        // Bottom-right quadrant maps to the bottom-right physical quadrant.
        assert_eq!(
            ui_scissor_rect_scaled(clip(960.0, 540.0, 1920.0, 1080.0), logical, physical),
            Some(GlScissor {
                x: 1280,
                y: 0,
                width: 1280,
                height: 720,
            })
        );
        // Non-integer scale rounds outward (1..2 of 3 -> 1.66..3.33 -> 1..4 physical).
        assert_eq!(
            ui_scissor_rect_scaled(clip(1.0, 1.0, 2.0, 2.0), [3, 3], [5, 5]),
            Some(GlScissor {
                x: 1,
                y: 1,
                width: 3,
                height: 3,
            })
        );
    }

    #[test]
    fn scaled_scissor_clips_to_framebuffer_and_skips_outside_rectangles() {
        let logical = [1920, 1080];
        let physical = [2560, 1440];
        // Oversized clip clamps to the whole physical framebuffer.
        assert_eq!(
            ui_scissor_rect_scaled(clip(-100.0, -100.0, 2000.0, 1200.0), logical, physical),
            Some(GlScissor {
                x: 0,
                y: 0,
                width: 2560,
                height: 1440,
            })
        );
        // Partially visible clip clamps right/bottom edges.
        assert_eq!(
            ui_scissor_rect_scaled(clip(1000.0, 500.0, 2000.0, 1200.0), logical, physical),
            Some(GlScissor {
                x: 1333,
                y: 0,
                width: 1227,
                height: 774,
            })
        );
        // Fully outside or empty clips are skipped.
        assert_eq!(
            ui_scissor_rect_scaled(clip(2000.0, 1200.0, 2100.0, 1300.0), logical, physical),
            None
        );
        assert_eq!(
            ui_scissor_rect_scaled(clip(10.0, 10.0, 10.0, 20.0), logical, physical),
            None
        );
    }

    #[test]
    fn scaled_scissor_handles_zero_huge_and_unrepresentable_values() {
        let full = clip(0.0, 0.0, 4.0, 4.0);
        // Zero logical or physical dimensions disable scaled drawing.
        assert_eq!(ui_scissor_rect_scaled(full, [0, 4], [8, 8]), None);
        assert_eq!(ui_scissor_rect_scaled(full, [4, 0], [8, 8]), None);
        assert_eq!(ui_scissor_rect_scaled(full, [4, 4], [0, 8]), None);
        assert_eq!(ui_scissor_rect_scaled(full, [4, 4], [8, 0]), None);
        assert_eq!(ui_scissor_rect_scaled(full, [0, 0], [0, 0]), None);

        // Huge finite clip rectangles saturate to the framebuffer.
        let huge = clip(-f32::MAX, -f32::MAX, f32::MAX, f32::MAX);
        assert_eq!(
            ui_scissor_rect_scaled(huge, [1920, 1080], [2560, 1440]),
            Some(GlScissor {
                x: 0,
                y: 0,
                width: 2560,
                height: 1440,
            })
        );
        // Huge physical targets that fit OpenGL's signed coordinates still clip cleanly.
        assert_eq!(
            ui_scissor_rect_scaled(
                clip(0.0, 0.0, 1.0, 1.0),
                [1, 1],
                [2_000_000_000, 1_000_000_000]
            ),
            Some(GlScissor {
                x: 0,
                y: 0,
                width: 2_000_000_000,
                height: 1_000_000_000,
            })
        );
        // Coordinates beyond i32::MAX cannot be passed to glScissor.
        assert_eq!(
            ui_scissor_rect_scaled(clip(0.0, 0.0, 1.0, 1.0), [1, 1], [u32::MAX, u32::MAX]),
            None
        );
    }

    #[test]
    fn physical_viewport_falls_back_to_logical_until_frame_begins() {
        assert_eq!(ui_physical_viewport([0, 0], [1920, 1080]), [1920, 1080]);
        assert_eq!(ui_physical_viewport([0, 1440], [1920, 1080]), [1920, 1080]);
        assert_eq!(
            ui_physical_viewport([2560, 1440], [1920, 1080]),
            [2560, 1440]
        );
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

    fn skinned_mesh(with_normals: bool) -> MeshAsset {
        let mesh = MeshAsset::new(
            vec![
                crate::assets::Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                crate::assets::Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                crate::assets::Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap();
        if with_normals {
            mesh.with_normals(vec![[0.0, 0.0, 1.0]; 3]).unwrap()
        } else {
            mesh
        }
    }

    fn huge_translation_motor() -> Motor {
        let mut coeffs = [0.0f32; 16];
        coeffs[0] = 1.0;
        coeffs[9] = 2.0e38;
        Motor::from_multivector(crate::ga::Pga3d::from_coefficients(coeffs).unwrap()).unwrap()
    }

    #[test]
    fn palette_motor_to_matrices_packs_column_major_matrices() {
        let identity_flat = palette_motor_to_matrices(&[Motor::identity()]).unwrap();
        assert_eq!(identity_flat, crate::render::identity().to_vec());

        let translation = Motor::translation(1.5, -2.0, 3.25).unwrap();
        let rotation = Motor::rotation([0.0, 1.0, 0.0], 0.5).unwrap();
        let composed = translation.compose(&rotation).unwrap();
        let palette = [translation, composed];
        let flat = palette_motor_to_matrices(&palette).unwrap();
        assert_eq!(flat.len(), 32);
        for (slot, motor) in palette.iter().enumerate() {
            let expected = motor.to_matrix().unwrap();
            assert_eq!(&flat[slot * 16..(slot + 1) * 16], expected.as_slice());
        }
        assert_eq!([flat[12], flat[13], flat[14]], [1.5, -2.0, 3.25]);
    }

    #[test]
    fn palette_conversion_rejects_invalid_and_update_is_transactional() {
        assert!(palette_motor_to_matrices(&[]).is_err());
        let too_many = vec![Motor::identity(); SKINNED_MAX_JOINTS + 1];
        assert!(palette_motor_to_matrices(&too_many).is_err());
        let huge = huge_translation_motor();
        assert!(palette_motor_to_matrices(&[Motor::identity(), huge]).is_err());

        let valid = [
            Motor::identity(),
            Motor::translation(1.0, 2.0, 3.0).unwrap(),
        ];
        let mut buffer = palette_motor_to_matrices(&valid).unwrap();
        let before = buffer.clone();
        assert!(write_palette_matrices(&[Motor::identity(), huge], &mut buffer).is_err());
        assert_eq!(buffer, before);
        assert!(write_palette_matrices(&valid[..1], &mut buffer).is_err());
        assert_eq!(buffer, before);

        let updated = [
            Motor::translation(-1.0, 0.5, 2.0).unwrap(),
            Motor::identity(),
        ];
        write_palette_matrices(&updated, &mut buffer).unwrap();
        assert_eq!(buffer.len(), 32);
        assert_eq!([buffer[12], buffer[13], buffer[14]], [-1.0, 0.5, 2.0]);
        assert_eq!(&buffer[16..], &crate::render::identity()[..]);
    }

    #[test]
    fn dq_palette_packing_is_deterministic_and_transactional() {
        let valid = [
            Motor::identity(),
            Motor::translation(1.0, 2.0, 3.0).unwrap(),
            Motor::rotation([0.0, 1.0, 0.0], 0.5).unwrap(),
        ];
        let (real, dual) = palette_motor_to_dq(&valid).unwrap();
        assert_eq!(real.len(), valid.len() * 4);
        assert_eq!(dual.len(), valid.len() * 4);
        // Identity motor packs to (0,0,0,1),(0,0,0,0).
        assert!((real[3] - 1.0).abs() < 1e-5);
        assert!(real[0].abs() < 1e-5 && real[1].abs() < 1e-5 && real[2].abs() < 1e-5);
        assert!(dual.iter().take(4).all(|v| v.abs() < 1e-4));

        let mut out_real = vec![0.0_f32; valid.len() * 4];
        let mut out_dual = vec![0.0_f32; valid.len() * 4];
        write_palette_dq(&valid, &mut out_real, &mut out_dual).unwrap();
        assert_eq!(out_real, real);
        assert_eq!(out_dual, dual);

        let before_real = out_real.clone();
        let before_dual = out_dual.clone();
        let huge = huge_translation_motor();
        assert!(write_palette_dq(
            &[Motor::identity(), huge, Motor::identity()],
            &mut out_real,
            &mut out_dual
        )
        .is_err());
        assert_eq!(out_real, before_real);
        assert_eq!(out_dual, before_dual);
        assert!(write_palette_dq(&valid[..2], &mut out_real, &mut out_dual).is_err());
        assert_eq!(out_real, before_real);
        assert!(palette_motor_to_dq(&[]).is_err());
    }

    #[test]
    fn skinned_mesh_data_builds_flat_attributes_and_zeros_unused_slots() {
        let mesh = skinned_mesh(true);
        let weights = [
            SkinWeights::rigid(1),
            SkinWeights::canonicalize(&[(0, 0.5), (2, 0.5)]).unwrap(),
            SkinWeights::rigid(0),
        ];
        let data = build_skinned_mesh_data(&mesh, &weights).unwrap();
        assert_eq!(data.positions.len(), 9);
        assert_eq!(data.uvs.len(), 6);
        assert_eq!(data.normals.len(), 9);
        assert_eq!(data.joints0.len(), 12);
        assert_eq!(data.weights0.len(), 12);
        assert_eq!(data.joints1.len(), 12);
        assert_eq!(data.weights1.len(), 12);
        assert_eq!(data.indices, vec![0, 1, 2]);
        assert_eq!(data.max_joint_used, 2);
        assert_eq!(&data.joints0[0..4], &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(&data.weights0[0..4], &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(&data.joints0[4..8], &[0.0, 2.0, 0.0, 0.0]);
        assert_eq!(data.weights0[4], 0.5);
        assert_eq!(data.weights0[5], 0.5);
        assert_eq!(&data.joints0[8..12], &[0.0, 0.0, 0.0, 0.0]);
        // Legacy four-influence weights produce an all-zero second attribute block.
        assert!(data.joints1.iter().all(|value| *value == 0.0));
        assert!(data.weights1.iter().all(|value| *value == 0.0));
        assert_eq!(&data.normals[0..3], &[0.0, 0.0, 1.0]);
    }

    #[test]
    fn skinned_mesh_eight_influence_layout_and_cpu_fallback_match() {
        let mesh = skinned_mesh(true);
        let eight = SkinWeights::canonicalize(&[
            (0, 0.125),
            (1, 0.125),
            (2, 0.125),
            (3, 0.125),
            (4, 0.125),
            (5, 0.125),
            (6, 0.125),
            (7, 0.125),
        ])
        .unwrap();
        let weights = vec![eight; 3];
        let data = build_skinned_mesh_data(&mesh, &weights).unwrap();
        assert_eq!(data.max_joint_used, 7);
        assert_eq!(&data.joints0[0..4], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(&data.joints1[0..4], &[4.0, 5.0, 6.0, 7.0]);
        assert_eq!(&data.weights0[0..4], &[0.125; 4]);
        assert_eq!(&data.weights1[0..4], &[0.125; 4]);

        let motors: Vec<Motor> = (0..8u16)
            .map(|joint| Motor::translation(f32::from(joint), f32::from(joint) * 2.0, 0.5).unwrap())
            .collect();
        let palette = PaletteData {
            matrices: palette_motor_to_matrices(&motors).unwrap(),
            dq_real: Vec::new(),
            dq_dual: Vec::new(),
            joint_count: motors.len(),
        };
        for (vertex, entry) in mesh.vertices.iter().enumerate() {
            let actual = skin_vertex_cpu(&data, &palette, vertex);
            let expected = [
                entry.position[0] + 3.5,
                entry.position[1] + 7.0,
                entry.position[2] + 0.5,
            ];
            for axis in 0..3 {
                assert!(
                    (actual[axis] - expected[axis]).abs() < 1.0e-5,
                    "vertex {vertex} axis {axis}: {actual:?} vs {expected:?}"
                );
            }
        }
    }

    #[test]
    fn skinned_mesh_validation_rejects_bad_geometry_and_normals() {
        let weights = vec![SkinWeights::rigid(0); 3];
        let no_normals = skinned_mesh(false);
        assert!(build_skinned_mesh_data(&no_normals, &weights)
            .unwrap_err()
            .contains("normal"));

        let mut bad_index = skinned_mesh(true);
        bad_index.indices = vec![0, 1, 5];
        assert!(build_skinned_mesh_data(&bad_index, &weights)
            .unwrap_err()
            .contains("index"));
        assert!(build_skinned_mesh_data(&skinned_mesh(true), &weights[..2])
            .unwrap_err()
            .contains("weight entries"));

        let mut bad_weights = weights;
        bad_weights[2] = SkinWeights::rigid(64);
        assert!(build_skinned_mesh_data(&skinned_mesh(true), &bad_weights)
            .unwrap_err()
            .contains("vertex 2"));
    }

    #[test]
    fn pack_lighting_default_matches_previous_constants() {
        let packed = pack_lighting(&RenderLighting::default());
        let default = RenderLighting::default();
        let expected_dir = crate::render::normalize_direction(DEFAULT_LIGHT_DIR).unwrap();
        assert_eq!(packed.ambient, default.ambient);
        assert_eq!(packed.direction, expected_dir);
        assert_eq!(packed.direction_color, default.direction_color);
        assert_eq!(packed.point_light_count, 0);
        assert_eq!(
            packed.point_positions,
            [0.0_f32; MAX_RENDER_POINT_LIGHTS * 4]
        );
        assert_eq!(packed.point_colors, [0.0_f32; MAX_RENDER_POINT_LIGHTS * 4]);
        // RenderLighting defaults must stay in sync with the GL constants.
        assert_eq!(default.ambient, [0.15, 0.15, 0.15]);
        assert_eq!(default.direction, DEFAULT_LIGHT_DIR);
        assert_eq!(default.direction_color, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn pack_lighting_packs_active_point_lights_and_normalizes_direction() {
        let mut lighting = RenderLighting {
            direction: [2.0, 0.0, 0.0],
            ambient: [0.1, 0.2, 0.3],
            direction_color: [0.4, 0.5, 0.6],
            ..RenderLighting::default()
        };
        lighting
            .with_point_light(crate::render::PointLight {
                position: [1.0, 2.0, 3.0],
                color: [0.7, 0.8, 0.9],
                range: 5.0,
            })
            .unwrap();
        let packed = pack_lighting(&lighting);
        assert_eq!(packed.direction, [1.0, 0.0, 0.0]);
        assert_eq!(packed.ambient, [0.1, 0.2, 0.3]);
        assert_eq!(packed.direction_color, [0.4, 0.5, 0.6]);
        assert_eq!(packed.point_light_count, 1);
        assert_eq!(&packed.point_positions[0..4], &[1.0, 2.0, 3.0, 5.0]);
        assert_eq!(&packed.point_colors[0..4], &[0.7, 0.8, 0.9, 1.0]);
        assert_eq!(&packed.point_positions[4..8], &[0.0; 4]);
        assert_eq!(&packed.point_colors[4..8], &[0.0; 4]);
    }

    #[test]
    fn pack_lighting_ignores_inactive_slots_and_clamps_count() {
        let mut lighting = RenderLighting::default();
        lighting.point_lights[0] = crate::render::PointLight {
            position: [9.0, 9.0, 9.0],
            color: [1.0, 1.0, 1.0],
            range: 2.0,
        };
        // count is 0, so slot must not be packed
        let packed = pack_lighting(&lighting);
        assert_eq!(packed.point_light_count, 0);
        assert_eq!(packed.point_positions[0], 0.0);

        lighting.point_light_count = MAX_RENDER_POINT_LIGHTS as u8;
        let packed = pack_lighting(&lighting);
        assert_eq!(packed.point_light_count, MAX_RENDER_POINT_LIGHTS as c_int);
        assert_eq!(&packed.point_positions[0..4], &[9.0, 9.0, 9.0, 2.0]);
    }

    #[test]
    fn custom_uniform_action_supports_typed_values_and_rejects_unsupported_kinds() {
        assert!(matches!(
            custom_uniform_action(&MaterialValue::vec2([0.0; 2]).unwrap()),
            Ok(CustomUniformAction::Vec2(_))
        ));
        assert!(matches!(
            custom_uniform_action(&MaterialValue::vec3([0.0; 3]).unwrap()),
            Ok(CustomUniformAction::Vec3(_))
        ));
        assert!(matches!(
            custom_uniform_action(&MaterialValue::vec4([0.0; 4]).unwrap()),
            Ok(CustomUniformAction::Vec4(_))
        ));
        assert!(matches!(
            custom_uniform_action(&MaterialValue::int(3)),
            Ok(CustomUniformAction::Int(3))
        ));
        assert!(matches!(
            custom_uniform_action(&MaterialValue::boolean(true)),
            Ok(CustomUniformAction::Bool(true))
        ));
        assert!(matches!(
            custom_uniform_action(&MaterialValue::mat4([0.0; 16]).unwrap()),
            Ok(CustomUniformAction::Mat4(_))
        ));
        // `Float` and `Mat3` have no matching shader API entry point.
        assert!(custom_uniform_action(&MaterialValue::float(1.0).unwrap()).is_err());
        assert!(custom_uniform_action(&MaterialValue::mat3([0.0; 9]).unwrap()).is_err());
    }

    fn custom_program_with_locations() -> CustomShaderProgram {
        CustomShaderProgram {
            program: 1,
            name: "custom".to_owned(),
            uniform_locations: BTreeMap::new(),
        }
    }

    fn custom_bindings(
        uniforms: Vec<MaterialUniformBinding>,
        textures: Vec<MaterialTextureBinding>,
    ) -> MaterialBindings {
        MaterialBindings { uniforms, textures }
    }

    #[test]
    fn validate_custom_program_bindings_requires_locations_kinds_and_slots() {
        let mut program = custom_program_with_locations();
        program.uniform_locations.insert("u_albedo".to_owned(), 5);
        program.uniform_locations.insert("u_texture".to_owned(), 3);

        let bindings = custom_bindings(
            vec![MaterialUniformBinding {
                name: "u_albedo".to_owned(),
                kind: ShaderUniformKind::Vec4,
                value: MaterialValue::vec4([1.0; 4]).unwrap(),
            }],
            vec![MaterialTextureBinding {
                sampler: "u_texture".to_owned(),
                slot: "checker".to_owned(),
            }],
        );
        // Missing texture slot.
        let texture_slot_ids = BTreeMap::new();
        assert!(validate_custom_program_bindings(&program, &bindings, &texture_slot_ids).is_err());

        // A complete plan validates.
        let mut texture_slot_ids = BTreeMap::new();
        texture_slot_ids.insert("checker".to_owned(), 9);
        assert!(validate_custom_program_bindings(&program, &bindings, &texture_slot_ids).is_ok());

        // An unknown uniform name is rejected.
        let bindings = custom_bindings(
            vec![MaterialUniformBinding {
                name: "u_missing".to_owned(),
                kind: ShaderUniformKind::Vec4,
                value: MaterialValue::vec4([1.0; 4]).unwrap(),
            }],
            Vec::new(),
        );
        assert!(validate_custom_program_bindings(&program, &bindings, &BTreeMap::new()).is_err());

        // A negative location is rejected.
        let mut program = custom_program_with_locations();
        program.uniform_locations.insert("u_albedo".to_owned(), -1);
        let bindings = custom_bindings(
            vec![MaterialUniformBinding {
                name: "u_albedo".to_owned(),
                kind: ShaderUniformKind::Vec4,
                value: MaterialValue::vec4([1.0; 4]).unwrap(),
            }],
            Vec::new(),
        );
        assert!(validate_custom_program_bindings(&program, &bindings, &BTreeMap::new()).is_err());

        // A `Float` value has no install action.
        let bindings = custom_bindings(
            vec![MaterialUniformBinding {
                name: "u_albedo".to_owned(),
                kind: ShaderUniformKind::Float,
                value: MaterialValue::float(1.0).unwrap(),
            }],
            Vec::new(),
        );
        assert!(validate_custom_program_bindings(&program, &bindings, &BTreeMap::new()).is_err());

        // A texture binding whose sampler has no location is rejected.
        let bindings = custom_bindings(
            Vec::new(),
            vec![MaterialTextureBinding {
                sampler: "u_missing".to_owned(),
                slot: "checker".to_owned(),
            }],
        );
        assert!(validate_custom_program_bindings(&program, &bindings, &BTreeMap::new()).is_err());
    }

    fn cache_test_source(name: &str, tag: &str) -> ShaderProgram {
        ShaderProgram::new(
            name,
            format!("#version 120\n// {tag}\nvoid main() {{}}"),
            format!("#version 120\n// {tag}\nvoid main() {{}}"),
        )
    }

    fn cache_test_key(source: &ShaderProgram) -> ShaderCacheKey {
        source
            .cache_key()
            .expect("test shader source must be valid")
    }

    fn cache_test_program(id: u32, name: &str) -> CustomShaderProgram {
        let mut uniform_locations = BTreeMap::new();
        uniform_locations.insert("u_tint".to_owned(), 3);
        // Missing/inactive uniforms are cached as -1.
        uniform_locations.insert("u_inactive".to_owned(), -1);
        CustomShaderProgram {
            program: id,
            name: name.to_owned(),
            uniform_locations,
        }
    }

    fn cache_test_handle(arena: &mut ResourceArena<()>) -> ResourceHandle {
        arena.insert(()).expect("test resource handle")
    }

    #[test]
    fn custom_shader_cache_reuses_programs_across_names_and_caches_locations() {
        let mut state = CustomShaderState::new(4);
        let source_a = cache_test_source("a", "shared");
        let source_b = cache_test_source("b", "shared");
        let key_a = cache_test_key(&source_a);
        let key_b = cache_test_key(&source_b);
        assert_eq!(key_a, key_b, "name must not affect the cache key");

        let mut compiles = 0_u32;
        let deletes = state
            .load_named("a", key_a, || {
                compiles += 1;
                Ok(cache_test_program(10, "a"))
            })
            .expect("first load must compile");
        assert!(deletes.is_empty());
        assert_eq!(compiles, 1);
        assert_eq!(
            state.stats(),
            ShaderCacheStats {
                hits: 0,
                misses: 1,
                evictions: 0,
                live: 1,
            }
        );

        let deletes = state
            .load_named("b", key_b, || {
                compiles += 1;
                Ok(cache_test_program(11, "b"))
            })
            .expect("same source under another name must reuse cache");
        assert!(deletes.is_empty());
        assert_eq!(compiles, 1, "repeated source must not compile again");
        assert_eq!(state.shader_key("a"), Some(key_a));
        assert_eq!(state.shader_key("b"), Some(key_b));
        assert_eq!(
            state.stats(),
            ShaderCacheStats {
                hits: 1,
                misses: 1,
                evictions: 0,
                live: 1,
            }
        );
        let entry = state.entries.get(&key_a).expect("cached entry");
        assert_eq!(entry.program.program, 10);
        assert_eq!(entry.program.uniform_locations.get("u_tint"), Some(&3));
        assert_eq!(entry.program.uniform_locations.get("u_inactive"), Some(&-1));

        // Loading the same name again preserves the existing contract error.
        let error = state
            .load_named("a", key_a, || Ok(cache_test_program(12, "a")))
            .expect_err("duplicate name must be rejected");
        assert!(error.contains("already loaded"));
        assert_eq!(compiles, 1);
        assert!(state.material_names.is_empty());
    }

    #[test]
    fn custom_shader_cache_evicts_lru_unreferenced_programs_deterministically() {
        let mut state = CustomShaderState::new(2);
        let keys = [
            cache_test_key(&cache_test_source("p1", "one")),
            cache_test_key(&cache_test_source("p2", "two")),
            cache_test_key(&cache_test_source("p3", "three")),
        ];
        // Unreferenced entries model programs retained without a live shader name.
        state.entries.insert(
            keys[0],
            CachedCustomProgram {
                program: cache_test_program(11, "p1"),
                last_used: 5,
            },
        );
        state.entries.insert(
            keys[1],
            CachedCustomProgram {
                program: cache_test_program(12, "p2"),
                last_used: 2,
            },
        );
        state.refresh_live();

        // Planning must not mutate state, and eviction picks the LRU entry (p2).
        let plan = state
            .plan_insertion(keys[2], None)
            .expect("one unreferenced entry can be evicted");
        assert_eq!(plan.replaced_key, None);
        assert_eq!(plan.evicted_keys, vec![keys[1]]);
        assert_eq!(state.entries.len(), 2);
        assert_eq!(state.stats().evictions, 0);

        let deletes = state.register_program("p3", keys[2], cache_test_program(13, "p3"), plan);
        assert_eq!(deletes, vec![12], "evicted program must be deleted");
        assert!(state.entries.contains_key(&keys[0]));
        assert!(!state.entries.contains_key(&keys[1]));
        assert!(state.entries.contains_key(&keys[2]));
        assert_eq!(
            state.stats(),
            ShaderCacheStats {
                hits: 0,
                misses: 0,
                evictions: 1,
                live: 2,
            }
        );

        // Deterministic tie-break: equal timestamps evict the smaller key first.
        let mut tied = CustomShaderState::new(2);
        tied.entries.insert(
            keys[1],
            CachedCustomProgram {
                program: cache_test_program(21, "p2"),
                last_used: 7,
            },
        );
        tied.entries.insert(
            keys[0],
            CachedCustomProgram {
                program: cache_test_program(20, "p1"),
                last_used: 7,
            },
        );
        let plan = tied
            .plan_insertion(keys[2], None)
            .expect("tie plan must succeed");
        let smaller = keys[0].min(keys[1]);
        assert_eq!(plan.evicted_keys, vec![smaller]);
    }

    #[test]
    fn custom_shader_cache_supports_raised_default_capacity() {
        let mut state = CustomShaderState::new(MAX_CACHED_PROGRAMS);
        let total = 65_u32;
        for index in 0..total {
            let name = format!("p{index}");
            let source = cache_test_source(&name, &format!("tag{index}"));
            let key = cache_test_key(&source);
            state
                .load_named(&name, key, || Ok(cache_test_program(index + 1, &name)))
                .unwrap_or_else(|err| panic!("load {name} at raised capacity: {err}"));
        }
        assert_eq!(state.entries.len(), usize::try_from(total).unwrap());
        assert_eq!(state.stats().live, usize::try_from(total).unwrap());
        assert_eq!(state.stats().evictions, 0);
    }

    #[test]
    fn custom_shader_cache_rejects_eviction_of_referenced_programs() {
        let mut state = CustomShaderState::new(2);
        let source_a = cache_test_source("a", "first");
        let source_b = cache_test_source("b", "second");
        let source_c = cache_test_source("c", "third");
        let key_a = cache_test_key(&source_a);
        let key_b = cache_test_key(&source_b);
        let key_c = cache_test_key(&source_c);
        state
            .load_named("a", key_a, || Ok(cache_test_program(1, "a")))
            .expect("load a");
        state
            .load_named("b", key_b, || Ok(cache_test_program(2, "b")))
            .expect("load b");

        let mut compiles = 0_u32;
        let error = state
            .load_named("c", key_c, || {
                compiles += 1;
                Ok(cache_test_program(3, "c"))
            })
            .expect_err("all cached programs are referenced");
        assert!(error.contains("cache is full"));
        assert_eq!(compiles, 0, "capacity error must precede compilation");
        assert_eq!(state.entries.len(), 2);
        assert_eq!(state.shader_key("a"), Some(key_a));
        assert_eq!(state.shader_key("b"), Some(key_b));
        assert_eq!(state.shader_key("c"), None);
        assert_eq!(state.stats().live, 2);
        assert_eq!(state.stats().evictions, 0);
    }

    #[test]
    fn custom_shader_reload_success_failure_and_idempotent_noop() {
        let mut state = CustomShaderState::new(2);
        let source_v1 = cache_test_source("main", "v1");
        let source_v2 = cache_test_source("main", "v2");
        let key_v1 = cache_test_key(&source_v1);
        let key_v2 = cache_test_key(&source_v2);
        assert_ne!(key_v1, key_v2);

        state
            .load_named("main", key_v1, || Ok(cache_test_program(1, "main")))
            .expect("initial load");
        let stats_after_load = state.stats();

        // Same source: idempotent no-op, no compile, no deletion, no stat changes.
        let mut unchanged_compiles = 0_u32;
        let (outcome, deletes) = state
            .reload_named("main", key_v1, || {
                unchanged_compiles += 1;
                Ok(cache_test_program(9, "main"))
            })
            .expect("identical source reload");
        assert_eq!(outcome, ReloadOutcome::Unchanged);
        assert!(deletes.is_empty());
        assert_eq!(unchanged_compiles, 0);
        assert_eq!(state.stats(), stats_after_load);
        assert_eq!(
            state
                .entries
                .get(&key_v1)
                .map(|entry| entry.program.program),
            Some(1)
        );

        // Failed compile: transactional rollback, old program remains active.
        let error = state
            .reload_named("main", key_v2, || Err("link failed".to_string()))
            .expect_err("compile failure must be returned");
        assert_eq!(error, "link failed");
        assert_eq!(state.shader_key("main"), Some(key_v1));
        assert_eq!(
            state
                .entries
                .get(&key_v1)
                .map(|entry| entry.program.program),
            Some(1)
        );
        assert!(!state.entries.contains_key(&key_v2));
        assert_eq!(state.stats().live, 1);

        // Successful reload: new program installed, old handle returned for deletion.
        let (outcome, deletes) = state
            .reload_named("main", key_v2, || Ok(cache_test_program(2, "main")))
            .expect("reload v2");
        assert_eq!(outcome, ReloadOutcome::Reloaded);
        assert_eq!(deletes, vec![1]);
        assert_eq!(state.shader_key("main"), Some(key_v2));
        assert!(!state.entries.contains_key(&key_v1));
        assert_eq!(
            state
                .entries
                .get(&key_v2)
                .map(|entry| entry.program.program),
            Some(2)
        );
        assert_eq!(
            state.stats(),
            ShaderCacheStats {
                hits: 0,
                misses: 3,
                evictions: 0,
                live: 1,
            }
        );

        // Reloading an unknown name is an explicit error without mutation.
        let error = state
            .reload_named("missing", key_v1, || Ok(cache_test_program(3, "missing")))
            .expect_err("unknown shader must be rejected");
        assert!(error.contains("not loaded"));
        assert_eq!(
            state.stats(),
            ShaderCacheStats {
                hits: 0,
                misses: 3,
                evictions: 0,
                live: 1,
            }
        );
    }

    #[test]
    fn custom_shader_reload_keeps_shared_program_until_last_reference_moves() {
        let mut state = CustomShaderState::new(3);
        let source_shared = cache_test_source("shared", "same");
        let source_new = cache_test_source("shared", "new");
        let key_shared = cache_test_key(&source_shared);
        let key_new = cache_test_key(&source_new);

        state
            .load_named("a", key_shared, || Ok(cache_test_program(7, "a")))
            .expect("load a");
        let deletes = state
            .load_named("b", key_shared, || Ok(cache_test_program(8, "b")))
            .expect("load b reuses shared program");
        assert!(deletes.is_empty());

        // Reloading "a" leaves the shared old program alive for "b".
        let (outcome, deletes) = state
            .reload_named("a", key_new, || Ok(cache_test_program(9, "a")))
            .expect("reload a");
        assert_eq!(outcome, ReloadOutcome::Reloaded);
        assert!(deletes.is_empty());
        assert_eq!(state.shader_key("b"), Some(key_shared));
        assert_eq!(
            state
                .entries
                .get(&key_shared)
                .map(|entry| entry.program.program),
            Some(7)
        );

        // Moving "b" to the cached new source releases the old shared program.
        let (outcome, deletes) = state
            .reload_named("b", key_new, || Ok(cache_test_program(10, "b")))
            .expect("reload b to cached source");
        assert_eq!(outcome, ReloadOutcome::Reloaded);
        assert_eq!(deletes, vec![7]);
        assert!(!state.entries.contains_key(&key_shared));
        assert_eq!(
            state
                .entries
                .get(&key_new)
                .map(|entry| entry.program.program),
            Some(9)
        );
        assert_eq!(state.stats().live, 1);
    }

    #[test]
    fn custom_shader_upload_material_rolls_back_on_compile_and_install_failure() {
        let mut arena = ResourceArena::new();
        let handle = cache_test_handle(&mut arena);
        let source = cache_test_source("mat", "alpha");
        let key = cache_test_key(&source);
        let mut state = CustomShaderState::new(2);

        // Compile succeeds, install fails: the fresh program is aborted and no state leaks.
        let mut aborted = None;
        let error = state
            .upload_material(
                handle,
                "mat",
                Some(key),
                || Ok(cache_test_program(55, "mat")),
                |_| Err("binding rejected".to_string()),
                |program_id| aborted = Some(program_id),
            )
            .expect_err("install failure must be returned");
        assert_eq!(error, "binding rejected");
        assert_eq!(aborted, Some(55));
        assert!(state.entries.is_empty());
        assert!(state.shader_names.is_empty());
        assert!(state.material_names.is_empty());
        assert_eq!(state.stats().live, 0);

        // Compile failure: no program created and no state mutation.
        let mut abort_called = false;
        let error = state
            .upload_material(
                handle,
                "mat",
                Some(key),
                || Err("compile failed".to_string()),
                |_| Ok(()),
                |_| abort_called = true,
            )
            .expect_err("compile failure must be returned");
        assert_eq!(error, "compile failed");
        assert!(!abort_called);
        assert!(state.entries.is_empty());
        assert!(state.material_names.is_empty());
    }

    #[test]
    fn custom_shader_upload_material_reuses_program_by_name_and_cache_key() {
        let mut arena = ResourceArena::new();
        let handle_first = cache_test_handle(&mut arena);
        let handle_second = cache_test_handle(&mut arena);
        let handle_third = cache_test_handle(&mut arena);
        let source = cache_test_source("mat", "alpha");
        let key = cache_test_key(&source);
        let mut state = CustomShaderState::new(2);

        // Successful upload caches the shader and records the material.
        let misses_before = state.stats().misses;
        let deletes = state
            .upload_material(
                handle_first,
                "mat",
                Some(key),
                || Ok(cache_test_program(66, "mat")),
                |program| {
                    assert_eq!(program.program, 66);
                    Ok(())
                },
                |_| panic!("successful upload must not abort"),
            )
            .expect("upload must succeed");
        assert!(deletes.is_empty());
        assert_eq!(state.stats().live, 1);
        assert_eq!(state.stats().misses, misses_before + 1);
        assert_eq!(
            state.material_names.get(&handle_first).map(String::as_str),
            Some("mat")
        );

        // Second material with the same shader name reuses the compiled program.
        let mut compiles = 0_u32;
        let deletes = state
            .upload_material(
                handle_second,
                "mat",
                None,
                || {
                    compiles += 1;
                    Ok(cache_test_program(77, "mat"))
                },
                |program| {
                    assert_eq!(program.program, 66);
                    Ok(())
                },
                |_| panic!("reuse must not abort"),
            )
            .expect("second material upload");
        assert!(deletes.is_empty());
        assert_eq!(compiles, 0);
        assert_eq!(state.material_names.len(), 2);
        assert_eq!(state.stats().live, 1);

        // A different shader name with identical source hits the program cache.
        let mut hit_compiles = 0_u32;
        let deletes = state
            .upload_material(
                handle_third,
                "mat_copy",
                Some(key),
                || {
                    hit_compiles += 1;
                    Ok(cache_test_program(88, "mat_copy"))
                },
                |program| {
                    assert_eq!(program.program, 66);
                    Ok(())
                },
                |_| panic!("cache hit must not abort"),
            )
            .expect("material with shared source");
        assert!(deletes.is_empty());
        assert_eq!(hit_compiles, 0);
        assert_eq!(state.stats().hits, 1);
        assert_eq!(state.shader_key("mat_copy"), Some(key));
    }

    #[test]
    fn custom_shader_upload_material_rejects_duplicate_handle() {
        let mut arena = ResourceArena::new();
        let handle = cache_test_handle(&mut arena);
        let source = cache_test_source("mat", "alpha");
        let key = cache_test_key(&source);
        let mut state = CustomShaderState::new(2);
        state
            .upload_material(
                handle,
                "mat",
                Some(key),
                || Ok(cache_test_program(66, "mat")),
                |_| Ok(()),
                |_| panic!("successful upload must not abort"),
            )
            .expect("initial upload must succeed");

        // Duplicate handle is rejected before install or compile.
        let mut install_called = false;
        let error = state
            .upload_material(
                handle,
                "mat",
                None,
                || Ok(cache_test_program(99, "mat")),
                |_| {
                    install_called = true;
                    Ok(())
                },
                |_| panic!("duplicate handle must not compile"),
            )
            .expect_err("duplicate material handle must be rejected");
        assert!(error.contains("already uploaded"));
        assert!(!install_called);
    }

    #[test]
    fn custom_shader_clear_deletes_all_programs_and_clears_materials() {
        let mut arena = ResourceArena::new();
        let handle = cache_test_handle(&mut arena);
        let mut state = CustomShaderState::new(4);
        let key_a = cache_test_key(&cache_test_source("a", "one"));
        let key_b = cache_test_key(&cache_test_source("b", "two"));

        state
            .load_named("a", key_a, || Ok(cache_test_program(41, "a")))
            .expect("load a");
        state
            .load_named("b", key_b, || Ok(cache_test_program(42, "b")))
            .expect("load b");
        state.material_names.insert(handle, "a".to_owned());
        assert_eq!(state.stats().live, 2);

        let mut handles = state.clear();
        handles.sort_unstable();
        assert_eq!(handles, vec![41, 42]);
        assert!(state.entries.is_empty());
        assert!(state.shader_names.is_empty());
        assert!(state.material_names.is_empty());
        assert_eq!(
            state.stats(),
            ShaderCacheStats {
                hits: 0,
                misses: 0,
                evictions: 0,
                live: 0,
            }
        );
        // Clearing twice (shutdown + drop) must not return stale handles.
        assert!(state.clear().is_empty());
    }

    #[test]
    fn pbr_uniform_values_validates_and_extracts_parameters() {
        use crate::material::PbrMaterialParams;

        let legacy = Material::new([0.25, 0.5, 0.75, 1.0]).unwrap();
        assert_eq!(pbr_uniform_values(&legacy), Ok(None));

        let params = PbrMaterialParams {
            base_color: [0.2, 0.4, 0.6, 0.8],
            metallic: 0.7,
            roughness: 0.35,
            emissive: [0.01, 0.02, 0.03],
            normal_scale: Some(2.0),
            occlusion_strength: Some(0.5),
        };
        let material = Material::pbr(params).unwrap();
        assert_eq!(
            pbr_uniform_values(&material),
            Ok(Some(PbrUniformValues {
                albedo: params.base_color,
                metallic: params.metallic,
                roughness: params.roughness,
                emissive: params.emissive,
            }))
        );

        // The PBR uniforms are sourced from `pbr.base_color`, not the legacy albedo field.
        let mut diverged = material;
        diverged.albedo = [1.0, 0.0, 0.0, 1.0];
        assert_eq!(
            pbr_uniform_values(&diverged)
                .unwrap()
                .map(|values| values.albedo),
            Some(params.base_color)
        );

        let invalid = [
            PbrMaterialParams {
                base_color: [f32::NAN, 0.0, 0.0, 1.0],
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                metallic: 1.5,
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                roughness: 0.03,
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                roughness: f32::INFINITY,
                ..PbrMaterialParams::default()
            },
            PbrMaterialParams {
                emissive: [0.0, -0.1, 0.0],
                ..PbrMaterialParams::default()
            },
        ];
        for (index, bad) in invalid.iter().copied().enumerate() {
            let broken = Material {
                albedo: bad.base_color,
                texture: None,
                pbr: Some(bad),
                pbr_textures: PbrTextureSlots::default(),
            };
            let error = pbr_uniform_values(&broken).unwrap_err();
            assert!(
                error.contains("invalid PBR material parameters"),
                "case {index}: {error}"
            );
        }
    }

    #[test]
    fn indexed_shader_selection_prefers_pbr_and_requires_normals() {
        assert_eq!(
            select_indexed_shader_kind(false, false, false),
            Ok(IndexedShaderKind::UnlitUntextured)
        );
        assert_eq!(
            select_indexed_shader_kind(false, false, true),
            Ok(IndexedShaderKind::UnlitTextured)
        );
        assert_eq!(
            select_indexed_shader_kind(false, true, false),
            Ok(IndexedShaderKind::LambertUntextured)
        );
        assert_eq!(
            select_indexed_shader_kind(false, true, true),
            Ok(IndexedShaderKind::LambertTextured)
        );
        assert_eq!(
            select_indexed_shader_kind(true, true, false),
            Ok(IndexedShaderKind::PbrUntextured)
        );
        assert_eq!(
            select_indexed_shader_kind(true, true, true),
            Ok(IndexedShaderKind::PbrTextured)
        );
        for textured in [false, true] {
            let error = select_indexed_shader_kind(true, false, textured).unwrap_err();
            assert!(error.contains("normals"), "textured={textured}: {error}");
        }
    }

    #[test]
    fn pbr_program_unavailable_error_preserves_variant_and_reason() {
        let untextured = pbr_program_unavailable_error(
            false,
            Some("GLSL fragment shader compilation failed: boom"),
        );
        assert!(untextured.contains("PBR material"));
        assert!(untextured.contains("untextured"));
        assert!(untextured.contains("boom"));

        let textured = pbr_program_unavailable_error(true, None);
        assert!(textured.contains("PBR material"));
        assert!(textured.contains("textured"));
        assert!(textured.contains("unavailable"));
    }

    #[test]
    fn pbr_shader_reflection_matches_uniform_contract() {
        for textured in [false, true] {
            let program = crate::shader::standard_material_shader_pbr_lit(textured);
            let reflection = program.reflect().unwrap();
            assert_eq!(
                reflection.uniform_kind("u_albedo"),
                Some(ShaderUniformKind::Vec4)
            );
            assert_eq!(
                reflection.uniform_kind("u_metallic"),
                Some(ShaderUniformKind::Float)
            );
            assert_eq!(
                reflection.uniform_kind("u_roughness"),
                Some(ShaderUniformKind::Float)
            );
            assert_eq!(
                reflection.uniform_kind("u_emissive"),
                Some(ShaderUniformKind::Vec3)
            );
            assert_eq!(
                reflection.uniform_kind("u_light_dir"),
                Some(ShaderUniformKind::Vec3)
            );
            assert_eq!(
                reflection.uniform_kind("u_light_color"),
                Some(ShaderUniformKind::Vec3)
            );
            assert_eq!(
                reflection.uniform_kind("u_ambient"),
                Some(ShaderUniformKind::Vec3)
            );
            assert_eq!(
                reflection.uniform_kind("u_point_pos"),
                Some(ShaderUniformKind::Vec4)
            );
            assert_eq!(
                reflection.uniform_kind("u_point_color"),
                Some(ShaderUniformKind::Vec4)
            );
            assert_eq!(
                reflection.uniform_kind("u_point_light_count"),
                Some(ShaderUniformKind::Int)
            );
            if textured {
                assert_eq!(
                    reflection.uniform_kind("u_texture"),
                    Some(ShaderUniformKind::Sampler2D)
                );
                assert_eq!(
                    reflection.uniform_kind("u_use_texture"),
                    Some(ShaderUniformKind::Int)
                );
            } else {
                assert_eq!(reflection.uniform_kind("u_texture"), None);
                assert_eq!(reflection.uniform_kind("u_use_texture"), None);
            }
            for (name, kind) in [
                ("u_metallic_roughness_map", ShaderUniformKind::Sampler2D),
                ("u_emissive_map", ShaderUniformKind::Sampler2D),
                ("u_occlusion_map", ShaderUniformKind::Sampler2D),
                ("u_has_mr_map", ShaderUniformKind::Int),
                ("u_has_emissive_map", ShaderUniformKind::Int),
                ("u_has_occlusion_map", ShaderUniformKind::Int),
            ] {
                assert_eq!(
                    reflection.uniform_kind(name),
                    Some(kind),
                    "{name} (textured={textured})"
                );
            }
            // The uniform names queried by `resolve_shader_locations` must match the
            // shader source declarations exactly.
            assert!(program.fragment.contains("uniform vec4 u_albedo;"));
            assert!(program.fragment.contains("uniform float u_metallic;"));
            assert!(program.fragment.contains("uniform float u_roughness;"));
            assert!(program.fragment.contains("uniform vec3 u_emissive;"));
            assert!(program
                .fragment
                .contains("uniform sampler2D u_metallic_roughness_map;"));
            assert!(program
                .fragment
                .contains("uniform sampler2D u_emissive_map;"));
            assert!(program
                .fragment
                .contains("uniform sampler2D u_occlusion_map;"));
            assert_pbr_color_grade_uniform_contract(
                &program,
                &reflection,
                &format!("textured={textured}"),
            );
        }
    }

    fn assert_pbr_color_grade_uniform_contract(
        program: &ShaderProgram,
        reflection: &crate::shader::ShaderReflection,
        context: &str,
    ) {
        for (name, kind) in [
            ("u_grade_enabled", ShaderUniformKind::Int),
            ("u_exposure_ev", ShaderUniformKind::Float),
            ("u_tone_map", ShaderUniformKind::Int),
            ("u_gamma", ShaderUniformKind::Float),
            ("u_contrast", ShaderUniformKind::Float),
            ("u_saturation", ShaderUniformKind::Float),
            ("u_temperature", ShaderUniformKind::Float),
            ("u_tint", ShaderUniformKind::Float),
            ("u_vignette", ShaderUniformKind::Float),
            ("u_viewport", ShaderUniformKind::Vec2),
        ] {
            assert_eq!(
                reflection.uniform_kind(name),
                Some(kind),
                "{context} uniform {name}"
            );
        }
        for declaration in [
            "uniform int u_grade_enabled;",
            "uniform float u_exposure_ev;",
            "uniform int u_tone_map;",
            "uniform float u_gamma;",
            "uniform float u_contrast;",
            "uniform float u_saturation;",
            "uniform float u_temperature;",
            "uniform float u_tint;",
            "uniform float u_vignette;",
            "uniform vec2 u_viewport;",
        ] {
            assert!(
                program.fragment.contains(declaration),
                "{context} missing {declaration}"
            );
        }
    }

    #[test]
    fn skinned_palette_uniform_budget_matches_matrix_and_dq_contracts() {
        assert_eq!(skinned_palette_required_components(16), 1088);
        assert_eq!(skinned_palette_required_components(8), 576);
        assert_eq!(skinned_palette_required_components(0), 64);
        assert_eq!(skinned_palette_required_components(usize::MAX), c_int::MAX);
    }

    #[test]
    fn skinned_program_selection_prefers_dq_and_reports_honest_errors() {
        let dq = 1_u8;
        let matrix = 2_u8;
        let (selected, use_dq) =
            select_skinned_program(Some(&dq), Some(&matrix), None, None, false).unwrap();
        assert_eq!(*selected, dq);
        assert!(use_dq);

        let (selected, use_dq) =
            select_skinned_program(None, Some(&matrix), Some("dq boom"), None, false).unwrap();
        assert_eq!(*selected, matrix);
        assert!(!use_dq);

        let (selected, use_dq) =
            select_skinned_program(Some(&dq), None, None, Some("matrix boom"), true).unwrap();
        assert_eq!(*selected, dq);
        assert!(use_dq);

        // Legacy Lambert skinned draws keep the previous fallback wording.
        assert_eq!(
            select_skinned_program::<u8>(None, None, Some("dq fail"), Some("matrix fail"), false)
                .unwrap_err(),
            "skinned shader programs are unavailable (DQ: dq fail; matrix: matrix fail)"
        );
        assert_eq!(
            select_skinned_program::<u8>(None, None, Some("dq fail"), None, false).unwrap_err(),
            "dq fail"
        );
        assert_eq!(
            select_skinned_program::<u8>(None, None, None, Some("matrix fail"), false).unwrap_err(),
            "matrix fail"
        );
        assert_eq!(
            select_skinned_program::<u8>(None, None, None, None, false).unwrap_err(),
            "skinned shader programs are unavailable"
        );

        // PBR skinned draws never silently fall back to Lambert.
        let both_pbr = select_skinned_program::<u8>(
            None,
            None,
            Some("dq pbr fail"),
            Some("matrix pbr fail"),
            true,
        )
        .unwrap_err();
        assert!(both_pbr.contains("PBR skinned shader programs are unavailable"));
        assert!(both_pbr.contains("dq pbr fail"));
        assert!(both_pbr.contains("matrix pbr fail"));
        assert!(!both_pbr.contains("Lambert"));

        let dq_pbr =
            select_skinned_program::<u8>(None, None, Some("dq pbr fail"), None, true).unwrap_err();
        assert!(dq_pbr.contains("PBR skinned shader programs are unavailable"));
        assert!(dq_pbr.contains("DQ: dq pbr fail"));

        let matrix_pbr =
            select_skinned_program::<u8>(None, None, None, Some("matrix pbr fail"), true)
                .unwrap_err();
        assert!(matrix_pbr.contains("PBR skinned shader programs are unavailable"));
        assert!(matrix_pbr.contains("matrix: matrix pbr fail"));

        assert_eq!(
            select_skinned_program::<u8>(None, None, None, None, true).unwrap_err(),
            "PBR skinned shader programs are unavailable"
        );
    }

    #[test]
    fn pbr_skinned_shader_reflection_matches_uniform_contract() {
        let lbs_programs = [
            standard_material_shader_pbr_skinned_lit(false),
            standard_material_shader_pbr_skinned_lit(true),
        ];
        for (index, program) in lbs_programs.iter().enumerate() {
            assert!(!program.name.contains("_330"));
            let reflection = program.reflect().unwrap();
            assert_eq!(
                reflection.uniform_kind("u_bone"),
                Some(ShaderUniformKind::Mat4)
            );
            assert_eq!(
                reflection.uniform_kind("u_bone_real"),
                None,
                "LBS must not expose DQ palette uniforms"
            );
            assert_eq!(reflection.attributes.len(), 7);
            assert!(reflection.attributes.iter().any(|name| name == "a_joints2"));
            assert!(reflection
                .attributes
                .iter()
                .any(|name| name == "a_weights2"));
            assert_pbr_skinned_fragment_contract(program, index == 1);
        }
        for version in [
            SkinnedShaderGlslVersion::Glsl120,
            SkinnedShaderGlslVersion::Glsl330,
        ] {
            for use_texture in [false, true] {
                let program = standard_material_shader_pbr_skinned_dq_lit(use_texture, version);
                let reflection = program.reflect().unwrap();
                assert_eq!(reflection.uniform_kind("u_bone"), None);
                assert_eq!(
                    reflection.uniform_kind("u_bone_real"),
                    Some(ShaderUniformKind::Vec4)
                );
                assert_eq!(
                    reflection.uniform_kind("u_bone_dual"),
                    Some(ShaderUniformKind::Vec4)
                );
                assert_eq!(reflection.attributes.len(), 7);
                assert!(reflection.attributes.iter().any(|name| name == "a_joints2"));
                assert!(reflection
                    .attributes
                    .iter()
                    .any(|name| name == "a_weights2"));
                assert_pbr_skinned_fragment_contract(&program, use_texture);
                assert!(program.vertex.starts_with(version.version_line()));
                assert!(program.fragment.starts_with(version.version_line()));
            }
        }
    }

    fn assert_pbr_skinned_fragment_contract(program: &ShaderProgram, textured: bool) {
        assert!(
            program.fragment.contains("uniform mat4 u_view;"),
            "{} must declare u_view in the fragment stage",
            program.name
        );
        let reflection = program.reflect().unwrap();
        assert_eq!(
            reflection.uniform_kind("u_view"),
            Some(ShaderUniformKind::Mat4)
        );
        for (name, kind) in [
            ("u_albedo", ShaderUniformKind::Vec4),
            ("u_metallic", ShaderUniformKind::Float),
            ("u_roughness", ShaderUniformKind::Float),
            ("u_emissive", ShaderUniformKind::Vec3),
            ("u_metallic_roughness_map", ShaderUniformKind::Sampler2D),
            ("u_emissive_map", ShaderUniformKind::Sampler2D),
            ("u_occlusion_map", ShaderUniformKind::Sampler2D),
            ("u_has_mr_map", ShaderUniformKind::Int),
            ("u_has_emissive_map", ShaderUniformKind::Int),
            ("u_has_occlusion_map", ShaderUniformKind::Int),
            ("u_light_dir", ShaderUniformKind::Vec3),
            ("u_light_color", ShaderUniformKind::Vec3),
            ("u_ambient", ShaderUniformKind::Vec3),
            ("u_point_pos", ShaderUniformKind::Vec4),
            ("u_point_color", ShaderUniformKind::Vec4),
            ("u_point_light_count", ShaderUniformKind::Int),
            ("u_projection", ShaderUniformKind::Mat4),
            ("u_model", ShaderUniformKind::Mat4),
        ] {
            assert_eq!(
                reflection.uniform_kind(name),
                Some(kind),
                "{} uniform {name}",
                program.name
            );
        }
        if textured {
            assert_eq!(
                reflection.uniform_kind("u_texture"),
                Some(ShaderUniformKind::Sampler2D)
            );
            assert_eq!(
                reflection.uniform_kind("u_use_texture"),
                Some(ShaderUniformKind::Int)
            );
            assert!(
                program.fragment.contains("texture2D")
                    || program.fragment.contains("texture(u_texture")
            );
        } else {
            assert_eq!(reflection.uniform_kind("u_texture"), None);
            assert_eq!(reflection.uniform_kind("u_use_texture"), None);
        }
        assert!(program.fragment.contains("GGX"));
        assert!(program.fragment.contains("Fresnel"));
        assert!(program.fragment.contains("Schlick"));
        assert!(program.fragment.contains("uniform vec4 u_albedo;"));
        assert!(program.fragment.contains("uniform float u_metallic;"));
        assert!(program.fragment.contains("uniform float u_roughness;"));
        assert!(program.fragment.contains("uniform vec3 u_emissive;"));
        assert!(program
            .fragment
            .contains("uniform sampler2D u_metallic_roughness_map;"));
        assert!(program
            .fragment
            .contains("uniform sampler2D u_emissive_map;"));
        assert!(program
            .fragment
            .contains("uniform sampler2D u_occlusion_map;"));
        assert!(program.fragment.contains("uniform int u_has_mr_map;"));
        assert!(program.fragment.contains("uniform int u_has_emissive_map;"));
        assert!(program
            .fragment
            .contains("uniform int u_has_occlusion_map;"));
        assert_pbr_color_grade_uniform_contract(program, &reflection, &program.name);
        assert!(program.fragment.contains("for (int i = 0; i < 16; i++)"));
    }

    #[test]
    fn pbr_texture_slot_validation_and_flags_are_deterministic() {
        use crate::material::PbrMaterialParams;

        let mut arena = ResourceArena::<()>::new();
        let mr = arena.insert(()).unwrap();
        let emissive = arena.insert(()).unwrap();
        let occlusion = arena.insert(()).unwrap();
        let params = PbrMaterialParams::default();

        let legacy = Material::new([0.5; 4]).unwrap();
        assert_eq!(validate_pbr_texture_slots(&legacy), Ok(()));
        assert_eq!(
            pbr_texture_flags(legacy.pbr_textures),
            PbrTextureFlags::default()
        );
        assert_eq!(validate_pbr_texture_handles(&legacy, |_| false), Ok(()));

        // Non-empty maps without PBR parameters are rejected.
        let maps_without_pbr = Material {
            albedo: [0.5; 4],
            texture: None,
            pbr: None,
            pbr_textures: PbrTextureSlots {
                metallic_roughness: Some(mr),
                emissive: None,
                occlusion: Some(occlusion),
            },
        };
        let error = validate_pbr_texture_slots(&maps_without_pbr).unwrap_err();
        assert!(error.contains("PBR texture maps"), "{error}");
        assert!(validate_pbr_texture_handles(&maps_without_pbr, |_| true).is_err());

        let slots = PbrTextureSlots {
            metallic_roughness: Some(mr),
            emissive: Some(emissive),
            occlusion: Some(occlusion),
        };
        let material = Material::pbr(params)
            .unwrap()
            .with_pbr_textures(slots)
            .unwrap();
        assert_eq!(
            pbr_texture_flags(material.pbr_textures),
            PbrTextureFlags {
                metallic_roughness: true,
                emissive: true,
                occlusion: true,
            }
        );
        assert_eq!(validate_pbr_texture_handles(&material, |_| true), Ok(()));

        // Only the missing handle is reported, and validation is left-to-right stable.
        let missing = [
            (
                PbrTextureSlots {
                    metallic_roughness: Some(mr),
                    ..PbrTextureSlots::default()
                },
                mr,
            ),
            (
                PbrTextureSlots {
                    emissive: Some(emissive),
                    ..PbrTextureSlots::default()
                },
                emissive,
            ),
            (
                PbrTextureSlots {
                    occlusion: Some(occlusion),
                    ..PbrTextureSlots::default()
                },
                occlusion,
            ),
        ];
        for (index, (partial, handle)) in missing.into_iter().enumerate() {
            let partial_material = Material::pbr(params)
                .unwrap()
                .with_pbr_textures(partial)
                .unwrap();
            let error =
                validate_pbr_texture_handles(&partial_material, |uploaded| uploaded != handle)
                    .unwrap_err();
            assert!(
                error.contains("unuploaded PBR texture map") && error.contains("handle"),
                "case {index}: {error}"
            );
        }
    }

    #[test]
    fn pbr_texture_binding_resolution_is_deterministic() {
        use crate::material::PbrMaterialParams;

        let mut arena = ResourceArena::<()>::new();
        let mr = arena.insert(()).unwrap();
        let emissive = arena.insert(()).unwrap();
        let occlusion = arena.insert(()).unwrap();
        let params = PbrMaterialParams::default();
        let slots = PbrTextureSlots {
            metallic_roughness: Some(mr),
            emissive: Some(emissive),
            occlusion: Some(occlusion),
        };
        let material = Material::pbr(params)
            .unwrap()
            .with_pbr_textures(slots)
            .unwrap();
        let maps_without_pbr = Material {
            albedo: [0.5; 4],
            texture: None,
            pbr: None,
            pbr_textures: PbrTextureSlots {
                metallic_roughness: Some(mr),
                emissive: None,
                occlusion: Some(occlusion),
            },
        };

        // Resolution preserves the slot-to-unit assignment and ignores empty slots.
        let resolved = resolve_pbr_texture_bindings(&material, |handle| {
            if handle == mr {
                Ok(11)
            } else if handle == emissive {
                Ok(22)
            } else {
                Ok(33)
            }
        })
        .unwrap();
        assert_eq!(
            resolved,
            PbrTextureBindings {
                metallic_roughness: Some(11),
                emissive: Some(22),
                occlusion: Some(33),
            }
        );
        assert_eq!(
            pbr_texture_flags(PbrTextureSlots {
                emissive: Some(emissive),
                ..PbrTextureSlots::default()
            }),
            PbrTextureFlags {
                metallic_roughness: false,
                emissive: true,
                occlusion: false,
            }
        );
        let empty_resolved = resolve_pbr_texture_bindings(
            &Material::pbr(params).unwrap(),
            |_| -> Result<u32, String> { panic!("empty slots must not resolve") },
        )
        .unwrap();
        assert_eq!(empty_resolved, PbrTextureBindings::default());
        assert_eq!(
            pbr_texture_flags(PbrTextureSlots::default()),
            PbrTextureFlags::default()
        );

        let error = resolve_pbr_texture_bindings(&material, |handle| {
            if handle == mr {
                Ok(1)
            } else {
                Err("unknown texture/render target handle".to_string())
            }
        })
        .unwrap_err();
        assert!(error.contains("PBR emissive map"), "{error}");
        assert!(error.contains("unknown texture/render target handle"));

        let error = resolve_pbr_texture_bindings(&maps_without_pbr, |handle| {
            if handle == occlusion {
                Err("missing".to_string())
            } else {
                Ok(1)
            }
        })
        .unwrap_err();
        assert!(error.contains("PBR occlusion map"), "{error}");
        assert!(error.contains("missing"), "{error}");
    }

    #[test]
    fn pack_color_grade_maps_settings_and_disabled_defaults() {
        assert_eq!(
            pack_color_grade(None, [128, 96]),
            Ok(PackedColorGrade {
                enabled: 0,
                exposure_ev: 0.0,
                tone_map: 0,
                gamma: 1.0,
                contrast: 1.0,
                saturation: 1.0,
                temperature: 0.0,
                tint: 0.0,
                vignette: 0.0,
                viewport: [128.0, 96.0],
            })
        );
        assert!(
            matches!(pack_color_grade(None, [0, 0]), Ok(packed) if packed.viewport == [1.0, 1.0])
        );

        for (operator, expected_id) in [
            (ToneMapOperator::None, 0),
            (ToneMapOperator::Reinhard, 1),
            (ToneMapOperator::AcesFitted, 2),
            (ToneMapOperator::Neutral, 3),
            (ToneMapOperator::Filmic, 4),
        ] {
            let settings = ColorGradeSettings {
                exposure_ev: -1.5,
                tone_map: operator,
                gamma: 1.8,
                contrast: 1.2,
                saturation: 0.5,
                temperature: 0.3,
                tint: -0.2,
                vignette_intensity: 0.4,
            };
            assert_eq!(
                pack_color_grade(Some(&settings), [320, 200]),
                Ok(PackedColorGrade {
                    enabled: 1,
                    exposure_ev: -1.5,
                    tone_map: expected_id,
                    gamma: 1.8,
                    contrast: 1.2,
                    saturation: 0.5,
                    temperature: 0.3,
                    tint: -0.2,
                    vignette: 0.4,
                    viewport: [320.0, 200.0],
                })
            );
        }

        let invalid = ColorGradeSettings {
            gamma: 0.0,
            ..ColorGradeSettings::default()
        };
        assert_eq!(
            pack_color_grade(Some(&invalid), [10, 10]),
            Err(ColorGradeError::InvalidSetting {
                field: "gamma",
                value: 0.0,
                min: 0.1,
                max: 4.0,
            })
        );
    }

    #[test]
    fn color_grade_state_set_clear_and_invalid_are_transactional() {
        let mut state = ColorGradeState::default();
        assert_eq!(state.settings(), None);
        assert!(matches!(state.pack([64, 64]), Ok(packed) if packed.enabled == 0));

        let valid = ColorGradeSettings {
            exposure_ev: 1.0,
            tone_map: ToneMapOperator::Filmic,
            vignette_intensity: 0.25,
            ..ColorGradeSettings::default()
        };
        assert_eq!(state.set(&valid), Ok(()));
        assert_eq!(state.settings(), Some(valid));
        let Ok(packed) = state.pack([64, 32]) else {
            panic!("valid color grade settings must pack");
        };
        assert_eq!(packed.enabled, 1);
        assert_eq!(packed.tone_map, 4);
        assert_eq!(packed.exposure_ev, 1.0);
        assert_eq!(packed.viewport, [64.0, 32.0]);

        let invalid = ColorGradeSettings {
            exposure_ev: f32::NAN,
            ..ColorGradeSettings::default()
        };
        assert!(matches!(
            state.set(&invalid),
            Err(ColorGradeError::InvalidSetting {
                field: "exposure_ev",
                ..
            })
        ));
        assert_eq!(state.settings(), Some(valid));

        state.clear();
        assert_eq!(state.settings(), None);
        assert!(matches!(state.pack([64, 64]), Ok(packed) if packed.enabled == 0));
    }

    mod fake_shader_api {
        use super::ShaderApi;
        use std::ffi::{c_char, c_int, c_void, CStr};
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::Mutex;

        static MISSING_UNIFORM: Mutex<String> = Mutex::new(String::new());
        static DELETED_PROGRAMS: AtomicU32 = AtomicU32::new(0);

        macro_rules! stub {
            ($name:ident($($arg:ty),*) -> $ret:ty) => {
                unsafe extern "system" fn $name($(_: $arg),*) -> $ret {
                    unreachable!("unexpected GL call in fake shader API")
                }
            };
        }

        stub!(create_shader(u32) -> u32);
        stub!(shader_source(u32, c_int, *const *const c_char, *const c_int) -> ());
        stub!(compile_shader(u32) -> ());
        stub!(get_shader_iv(u32, u32, *mut c_int) -> ());
        stub!(get_shader_info_log(u32, c_int, *mut c_int, *mut c_char) -> ());
        stub!(delete_shader(u32) -> ());
        stub!(create_program() -> u32);
        stub!(attach_shader(u32, u32) -> ());
        stub!(link_program(u32) -> ());
        stub!(get_program_iv(u32, u32, *mut c_int) -> ());
        stub!(get_program_info_log(u32, c_int, *mut c_int, *mut c_char) -> ());
        stub!(use_program(u32) -> ());
        stub!(active_texture(u32) -> ());
        stub!(uniform_matrix_4fv(c_int, c_int, u8, *const f32) -> ());
        stub!(uniform_4f(c_int, f32, f32, f32, f32) -> ());
        stub!(uniform_3f(c_int, f32, f32, f32) -> ());
        stub!(uniform_4fv(c_int, c_int, *const f32) -> ());
        stub!(uniform_2f(c_int, f32, f32) -> ());
        stub!(uniform_1f(c_int, f32) -> ());
        stub!(uniform_1i(c_int, c_int) -> ());
        stub!(vertex_attrib_pointer(u32, c_int, u32, u8, c_int, *const c_void) -> ());
        stub!(enable_vertex_attrib_array(u32) -> ());
        stub!(disable_vertex_attrib_array(u32) -> ());

        unsafe extern "system" fn delete_program(_program: u32) {
            DELETED_PROGRAMS.fetch_add(1, Ordering::SeqCst);
        }

        unsafe extern "system" fn get_uniform_location(
            _program: u32,
            name: *const c_char,
        ) -> c_int {
            let name = CStr::from_ptr(name).to_string_lossy();
            let missing = match MISSING_UNIFORM.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if name.as_ref() == missing.as_str() {
                -1
            } else {
                1
            }
        }

        unsafe extern "system" fn get_attrib_location(
            _program: u32,
            _name: *const c_char,
        ) -> c_int {
            1
        }

        pub(super) fn api() -> ShaderApi {
            ShaderApi {
                create_shader,
                shader_source,
                compile_shader,
                get_shader_iv,
                get_shader_info_log,
                delete_shader,
                create_program,
                attach_shader,
                link_program,
                get_program_iv,
                get_program_info_log,
                delete_program,
                use_program,
                active_texture,
                get_uniform_location,
                get_attrib_location,
                uniform_matrix_4fv,
                uniform_4f,
                uniform_3f,
                uniform_4fv,
                uniform_2f,
                uniform_1f,
                uniform_1i,
                vertex_attrib_pointer,
                enable_vertex_attrib_array,
                disable_vertex_attrib_array,
            }
        }

        pub(super) fn set_missing(name: &str) {
            let mut value = match MISSING_UNIFORM.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            *value = name.to_owned();
        }

        pub(super) fn deleted_programs() -> u32 {
            DELETED_PROGRAMS.load(Ordering::SeqCst)
        }

        pub(super) fn reset_deleted_programs() {
            DELETED_PROGRAMS.store(0, Ordering::SeqCst);
        }
    }

    #[test]
    fn pbr_reflection_validation_rejects_missing_grade_uniforms_on_mock_api() {
        let api = fake_shader_api::api();
        for textured in [false, true] {
            let source = crate::shader::standard_material_shader_pbr_lit(textured);
            let flags = ShaderVariantFlags {
                textured,
                shading: ShadingMode::Pbr,
                skinning: SkinningMode::None,
            };
            fake_shader_api::set_missing("");
            let program = match resolve_shader_locations(&api, 1, &source.name, flags) {
                Ok(program) => program,
                Err(error) => panic!("valid mock reflection failed: {error}"),
            };
            assert!(program.u_grade_enabled >= 0);
            assert!(program.u_viewport >= 0);
            for name in [
                "u_grade_enabled",
                "u_exposure_ev",
                "u_tone_map",
                "u_gamma",
                "u_contrast",
                "u_saturation",
                "u_temperature",
                "u_tint",
                "u_vignette",
                "u_viewport",
            ] {
                fake_shader_api::reset_deleted_programs();
                fake_shader_api::set_missing(name);
                let Err(error) = resolve_shader_locations(&api, 1, &source.name, flags) else {
                    panic!("missing grade uniform {name} must be rejected");
                };
                assert!(
                    error.contains("missing required uniforms or attributes"),
                    "{name} (textured={textured}): {error}"
                );
                assert_eq!(fake_shader_api::deleted_programs(), 1);
            }
        }
        fake_shader_api::set_missing("");
    }
}
