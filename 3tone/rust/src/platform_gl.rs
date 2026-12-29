//! Shared fixed-function OpenGL 1.1 renderer used by native window-system backends.
//!
//! The module owns the OpenGL command translation and resource lifetime. Each platform
//! backend owns the native context and keeps it current around calls into this renderer.
//! Unsafe FFI is confined here and in the platform adapters.

#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::unreadable_literal
)]

use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::ptr;

use crate::assets::{MeshAsset, TextureAsset};
use crate::render::{identity, DrawCommand, Mat4, Material, Renderer};
use crate::resource::ResourceHandle;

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
const GL_FRAMEBUFFER: u32 = 0x8D40;
const GL_RENDERBUFFER: u32 = 0x8D41;
const GL_COLOR_ATTACHMENT0: u32 = 0x8CE0;
const GL_DEPTH_ATTACHMENT: u32 = 0x8D00;
const GL_DEPTH_COMPONENT24: u32 = 0x81A6;
const GL_FRAMEBUFFER_COMPLETE: u32 = 0x8CD5;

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
        if pointer.is_null() {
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
        Self {
            viewport: [1, 1],
            meshes: BTreeMap::new(),
            textures: BTreeMap::new(),
            materials: BTreeMap::new(),
            render_targets: BTreeMap::new(),
            bound_target: None,
            fbo: FboApi::load(),
            view: identity(),
            projection: identity(),
        }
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
        // Never leave an offscreen target bound across frame/present boundaries.
        self.bind_default_target();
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
