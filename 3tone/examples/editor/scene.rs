//! Real 3D viewport scene: procedural meshes, texture/material uploads, and draw
//! command recording through the engine [`Renderer`] contract.
//!
//! The scene renders a checkered floor and a rotating object (cube, sphere, or
//! quad) with the lit shader path. Upload failures and draw errors are reported as
//! typed strings and surfaced in the editor console; they never panic, and the
//! rest of the UI stays usable.

use threetone::assets::{MeshAsset, TextureAsset, Vertex3};
use threetone::render::{identity, Camera, CommandBuffer, DrawCommand, Mat4, Material, Renderer};
use threetone::resource::{ResourceArena, ResourceHandle};

use crate::lang::{self, Lang};
use crate::location_scene::{LocationPreviewFrame, LocationViewport};
use crate::model::MeshShape;

const FALLBACK_TEXTURE_SIZE: u32 = 64;
const FALLBACK_CHECKER_CELLS: u32 = 8;
const SPHERE_SEGMENTS: u32 = 16;
const SPHERE_RINGS: u32 = 10;
const FLOOR_SCALE: f32 = 5.0;

/// Per-frame inputs for recording the viewport 3D pass.
pub struct SceneFrame<'a> {
    /// Physical framebuffer size in pixels.
    pub framebuffer: [u32; 2],
    /// Viewport content rectangle in logical pixels (top-left origin).
    pub viewport_rect: Option<threetone::ui_core::Rect>,
    /// Logical-to-physical pixel scale.
    pub pixels_per_point: f32,
    /// Full-frame clear color (RGBA).
    pub background: [f32; 4],
    /// Orbit camera eye position in world space.
    pub eye: [f32; 3],
    /// Orbit camera target in world space.
    pub target: [f32; 3],
    /// Object rotation phase in radians.
    pub phase: f32,
    /// Object mesh shape.
    pub mesh_shape: MeshShape,
    /// Whether the `SceneOutput` mesh is visible.
    pub visible: bool,
    /// RGB tint from the graph.
    pub tint: [f32; 3],
    /// Brightness multiplier from the graph.
    pub brightness: f64,
    /// Active texture from the graph or content preview.
    pub texture: Option<&'a TextureAsset>,
    /// Active native location preview (when the Location mode is enabled).
    pub location: Option<LocationPreviewFrame<'a>>,
    /// Skinned mesh preview built on engine `SkeletonAsset`/`MeshAsset`.
    pub rig_preview: Option<&'a MeshAsset>,
}

/// Owned GPU resources and command recording state for the editor viewport.
pub struct ViewportScene {
    cube_mesh: ResourceHandle,
    sphere_mesh: ResourceHandle,
    plane_mesh: ResourceHandle,
    cube_indices: u32,
    sphere_indices: u32,
    plane_indices: u32,
    texture: ResourceHandle,
    object_material: ResourceHandle,
    floor_material: ResourceHandle,
    rig_mesh: ResourceHandle,
    rig_material: ResourceHandle,
    rig_preview_uploaded: bool,
    rig_preview_checksum: Option<u64>,
    rig_preview_indices: u32,
    cube_data: MeshAsset,
    sphere_data: MeshAsset,
    plane_data: MeshAsset,
    fallback_texture: TextureAsset,
    meshes_uploaded: bool,
    texture_uploaded: bool,
    materials_uploaded: bool,
    texture_checksum: Option<u64>,
    object_albedo: Option<[f32; 4]>,
    floor_albedo: Option<[f32; 4]>,
    camera: Camera,
    commands: CommandBuffer,
    pending: Vec<DrawCommand>,
    error: Option<String>,
    pending_log: Option<String>,
    location: LocationViewport,
    lang: Lang,
}

impl ViewportScene {
    /// Create the scene resources (CPU-side meshes/texture and resource handles).
    #[cfg(test)]
    pub fn new() -> Result<Self, String> {
        Self::new_for(Lang::Ru)
    }

    /// Create the scene resources with a localized diagnostics locale.
    pub fn new_for(lang: Lang) -> Result<Self, String> {
        let mut arena = ResourceArena::new();
        let insert = |arena: &mut ResourceArena<()>| -> Result<ResourceHandle, String> {
            arena.insert(()).map_err(|error| error.to_string())
        };
        let cube_mesh = insert(&mut arena)?;
        let sphere_mesh = insert(&mut arena)?;
        let plane_mesh = insert(&mut arena)?;
        let texture = insert(&mut arena)?;
        let object_material = insert(&mut arena)?;
        let floor_material = insert(&mut arena)?;
        let rig_mesh = insert(&mut arena)?;
        let rig_material = insert(&mut arena)?;
        let cube_data = build_cube_mesh(lang)?;
        let sphere_data = build_sphere_mesh(lang)?;
        let plane_data = build_plane_mesh(lang)?;
        let fallback_texture = build_fallback_texture(lang)?;
        let cube_indices = index_count(&cube_data, lang)?;
        let sphere_indices = index_count(&sphere_data, lang)?;
        let plane_indices = index_count(&plane_data, lang)?;
        let _ = arena;
        Ok(Self {
            cube_mesh,
            sphere_mesh,
            plane_mesh,
            cube_indices,
            sphere_indices,
            plane_indices,
            texture,
            object_material,
            floor_material,
            rig_mesh,
            rig_material,
            rig_preview_uploaded: false,
            rig_preview_checksum: None,
            rig_preview_indices: 0,
            cube_data,
            sphere_data,
            plane_data,
            fallback_texture,
            meshes_uploaded: false,
            texture_uploaded: false,
            materials_uploaded: false,
            texture_checksum: None,
            object_albedo: None,
            floor_albedo: None,
            camera: Camera::default(),
            commands: CommandBuffer::default(),
            pending: Vec::with_capacity(16),
            error: None,
            pending_log: None,
            location: LocationViewport::new(),
            lang,
        })
    }

    /// Update the locale used for newly generated diagnostics.
    pub fn set_lang(&mut self, lang: Lang) {
        self.lang = lang;
    }

    /// Latest scene error, if the 3D pass is currently unavailable.
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Drain a newly observed error message for one-time console logging.
    pub fn take_log(&mut self) -> Option<String> {
        self.pending_log.take()
    }

    fn fail(&mut self, message: String) -> String {
        if self.error.as_deref() != Some(message.as_str()) {
            self.pending_log = Some(message.clone());
        }
        self.error = Some(message.clone());
        message
    }

    fn clear_error(&mut self) {
        if self.error.is_some() {
            self.pending_log = Some(lang::msg_scene_recovered(self.lang));
        }
        self.error = None;
    }

    /// Record and submit the viewport 3D pass for one frame.
    ///
    /// Always submits a full-screen clear; when a viewport rectangle is visible the
    /// 3D scene is drawn scissored to that rectangle with a perspective camera and
    /// then the GL viewport is restored to the framebuffer.
    pub fn render(
        &mut self,
        renderer: &mut dyn Renderer,
        frame: &SceneFrame<'_>,
    ) -> Result<(), String> {
        let lang = self.lang;
        let [fb_width, fb_height] = frame.framebuffer;
        if fb_width == 0 || fb_height == 0 {
            return Err(self.fail(lang.s().err_scene_framebuffer_zero.to_string()));
        }
        self.pending.clear();
        self.pending.push(DrawCommand::SetViewport {
            x: 0,
            y: 0,
            width: fb_width,
            height: fb_height,
        });
        self.pending.push(DrawCommand::Clear {
            color: frame.background,
            depth: 1.0,
        });

        let viewport = frame
            .viewport_rect
            .and_then(|rect| physical_viewport(rect, frame.pixels_per_point, fb_width, fb_height))
            .filter(|viewport| viewport.width >= 8 && viewport.height >= 8);

        if let Some(viewport) = viewport {
            if let Err(error) = self.record_scene(renderer, frame, viewport, fb_width, fb_height) {
                let message = self.fail(error);
                // Keep the window painted even when the 3D pass is unavailable.
                let clear = [
                    DrawCommand::SetViewport {
                        x: 0,
                        y: 0,
                        width: fb_width,
                        height: fb_height,
                    },
                    DrawCommand::Clear {
                        color: frame.background,
                        depth: 1.0,
                    },
                ];
                let _ = renderer.submit(&clear);
                return Err(message);
            }
        }
        self.submit_pending(renderer)
    }

    fn record_scene(
        &mut self,
        renderer: &mut dyn Renderer,
        frame: &SceneFrame<'_>,
        viewport: PhysicalViewport,
        fb_width: u32,
        fb_height: u32,
    ) -> Result<(), String> {
        let lang = self.lang;
        let aspect = viewport.width as f32 / viewport.height as f32;
        self.camera
            .set_perspective(0.85, aspect, 0.1, 220.0)
            .map_err(|error| {
                lang::msg_with_error(
                    lang,
                    lang.s().err_scene_camera_projection,
                    &error.to_string(),
                )
            })?;
        self.camera
            .look_at(frame.eye, frame.target, [0.0, 1.0, 0.0])
            .map_err(|error| {
                lang::msg_with_error(lang, lang.s().err_scene_camera_view, &error.to_string())
            })?;
        if let Some(location) = &frame.location {
            self.pending.push(DrawCommand::SetViewport {
                x: viewport.x,
                y: viewport.y,
                width: viewport.width,
                height: viewport.height,
            });
            self.pending.push(DrawCommand::SetCamera {
                view: *self.camera.view(),
                projection: *self.camera.projection(),
            });
            self.pending.push(DrawCommand::Clear {
                color: frame.background,
                depth: 1.0,
            });
            let view = *self.camera.view();
            let projection = *self.camera.projection();
            if let Err(error) = self.location.append_commands(
                renderer,
                location,
                &view,
                &projection,
                &mut self.pending,
            ) {
                let message = self.fail(error);
                return Err(message);
            }
            self.pending.push(DrawCommand::SetViewport {
                x: 0,
                y: 0,
                width: fb_width,
                height: fb_height,
            });
            return Ok(());
        }
        let albedo = object_albedo(frame.tint, frame.brightness);
        let floor_albedo = [0.20_f32, 0.23, 0.29, 1.0];
        self.ensure_uploaded(renderer, frame.texture, albedo, floor_albedo)?;
        self.pending.push(DrawCommand::SetViewport {
            x: viewport.x,
            y: viewport.y,
            width: viewport.width,
            height: viewport.height,
        });
        self.pending.push(DrawCommand::SetCamera {
            view: *self.camera.view(),
            projection: *self.camera.projection(),
        });
        self.pending.push(DrawCommand::Clear {
            color: frame.background,
            depth: 1.0,
        });
        let floor_model = mat4_mul(
            &translation_matrix(0.0, -0.02, 0.0),
            &scale_matrix(FLOOR_SCALE, 1.0, FLOOR_SCALE),
        );
        self.pending.push(DrawCommand::DrawIndexed {
            mesh: self.plane_mesh,
            material: self.floor_material,
            model: floor_model,
            index_count: self.plane_indices,
        });
        if let Some(preview_mesh) = frame.rig_preview {
            self.ensure_rig_preview_uploaded(renderer, preview_mesh)?;
            if self.rig_preview_indices > 0 {
                self.pending.push(DrawCommand::DrawIndexed {
                    mesh: self.rig_mesh,
                    material: self.rig_material,
                    model: translation_matrix(0.0, 0.0, 0.0),
                    index_count: self.rig_preview_indices,
                });
            }
        } else if frame.visible {
            let phase = if frame.phase.is_finite() {
                frame.phase
            } else {
                0.0
            };
            let (mesh, material, index_count, model) = match frame.mesh_shape {
                MeshShape::Cube => (
                    self.cube_mesh,
                    self.object_material,
                    self.cube_indices,
                    mat4_mul(
                        &translation_matrix(0.0, 0.85, 0.0),
                        &mat4_mul(&rotation_y_matrix(phase), &scale_matrix(0.95, 0.95, 0.95)),
                    ),
                ),
                MeshShape::Sphere => (
                    self.sphere_mesh,
                    self.object_material,
                    self.sphere_indices,
                    mat4_mul(
                        &translation_matrix(0.0, 0.85, 0.0),
                        &mat4_mul(&rotation_y_matrix(phase), &scale_matrix(0.72, 0.72, 0.72)),
                    ),
                ),
                MeshShape::Quad => (
                    self.plane_mesh,
                    self.object_material,
                    self.plane_indices,
                    mat4_mul(
                        &translation_matrix(0.0, 0.85, 0.0),
                        &mat4_mul(&rotation_y_matrix(phase), &scale_matrix(1.5, 1.0, 0.9)),
                    ),
                ),
            };
            self.pending.push(DrawCommand::DrawIndexed {
                mesh,
                material,
                model,
                index_count,
            });
        }
        self.pending.push(DrawCommand::SetViewport {
            x: 0,
            y: 0,
            width: fb_width,
            height: fb_height,
        });
        Ok(())
    }

    fn submit_pending(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        let lang = self.lang;
        self.commands.begin().map_err(|error| {
            self.fail(lang::msg_with_error(
                lang,
                lang.s().err_scene_cmd_begin,
                &error.to_string(),
            ))
        })?;
        for index in 0..self.pending.len() {
            let command = self.pending[index].clone();
            if let Err(error) = self.commands.push(command) {
                let _ = self.commands.end();
                return Err(self.fail(lang::msg_with_error(
                    lang,
                    lang.s().err_scene_cmd_push,
                    &error.to_string(),
                )));
            }
        }
        if let Err(error) = self.commands.end() {
            return Err(self.fail(lang::msg_with_error(
                lang,
                lang.s().err_scene_cmd_end,
                &error.to_string(),
            )));
        }
        match renderer.submit(self.commands.commands()) {
            Ok(()) => {
                self.clear_error();
                Ok(())
            }
            Err(error) => Err(self.fail(lang::msg_with_error(
                lang,
                lang.s().err_scene_render,
                &error,
            ))),
        }
    }

    fn ensure_uploaded(
        &mut self,
        renderer: &mut dyn Renderer,
        texture: Option<&TextureAsset>,
        object_albedo: [f32; 4],
        floor_albedo: [f32; 4],
    ) -> Result<(), String> {
        let lang = self.lang;
        let s = lang.s();
        let texture = match texture {
            Some(texture) => texture,
            None => &self.fallback_texture,
        };
        if !self.meshes_uploaded {
            renderer
                .upload_mesh(self.cube_mesh, &self.cube_data)
                .map_err(|error| lang::msg_with_error(lang, s.err_scene_mesh_upload, &error))?;
            renderer
                .upload_mesh(self.sphere_mesh, &self.sphere_data)
                .map_err(|error| lang::msg_with_error(lang, s.err_scene_mesh_upload, &error))?;
            renderer
                .upload_mesh(self.plane_mesh, &self.plane_data)
                .map_err(|error| lang::msg_with_error(lang, s.err_scene_mesh_upload, &error))?;
            self.meshes_uploaded = true;
        }
        let checksum = texture_checksum(texture);
        if self.texture_checksum != Some(checksum) {
            if self.texture_uploaded {
                renderer.release_resource(self.texture).map_err(|error| {
                    lang::msg_with_error(lang, s.err_scene_texture_release, &error)
                })?;
                self.texture_uploaded = false;
            }
            renderer
                .upload_texture(self.texture, texture)
                .map_err(|error| lang::msg_with_error(lang, s.err_scene_texture_upload, &error))?;
            self.texture_uploaded = true;
            self.texture_checksum = Some(checksum);
        }
        if self.object_albedo != Some(object_albedo) || !self.materials_uploaded {
            if self.materials_uploaded {
                renderer
                    .release_resource(self.object_material)
                    .map_err(|error| {
                        lang::msg_with_error(lang, s.err_scene_material_release, &error)
                    })?;
            }
            let material =
                Material::with_texture(object_albedo, self.texture).map_err(|error| {
                    lang::msg_with_error(lang, s.err_scene_material_validate, &error)
                })?;
            renderer
                .upload_material(self.object_material, &material)
                .map_err(|error| lang::msg_with_error(lang, s.err_scene_material_upload, &error))?;
            self.object_albedo = Some(object_albedo);
        }
        if self.floor_albedo != Some(floor_albedo) || !self.materials_uploaded {
            if self.materials_uploaded && self.floor_albedo.is_some() {
                renderer
                    .release_resource(self.floor_material)
                    .map_err(|error| {
                        lang::msg_with_error(lang, s.err_scene_material_release, &error)
                    })?;
            }
            let material = Material::with_texture(floor_albedo, self.texture).map_err(|error| {
                lang::msg_with_error(lang, s.err_scene_material_validate, &error)
            })?;
            renderer
                .upload_material(self.floor_material, &material)
                .map_err(|error| lang::msg_with_error(lang, s.err_scene_material_upload, &error))?;
            self.floor_albedo = Some(floor_albedo);
        }
        if self.texture_uploaded {
            self.materials_uploaded = true;
        }
        Ok(())
    }

    fn ensure_rig_preview_uploaded(
        &mut self,
        renderer: &mut dyn Renderer,
        mesh: &MeshAsset,
    ) -> Result<(), String> {
        let lang = self.lang;
        let s = lang.s();
        let checksum = mesh_checksum(mesh);
        if self.rig_preview_checksum == Some(checksum) && self.rig_preview_uploaded {
            return Ok(());
        }
        if self.rig_preview_uploaded {
            renderer
                .release_resource(self.rig_mesh)
                .map_err(|error| lang::msg_with_error(lang, s.err_scene_mesh_upload, &error))?;
            renderer
                .release_resource(self.rig_material)
                .map_err(|error| {
                    lang::msg_with_error(lang, s.err_scene_material_release, &error)
                })?;
            self.rig_preview_uploaded = false;
        }
        let indices = u32::try_from(mesh.indices.len())
            .map_err(|_| lang.s().err_scene_mesh_indices.to_string())?;
        renderer
            .upload_mesh(self.rig_mesh, mesh)
            .map_err(|error| lang::msg_with_error(lang, s.err_scene_mesh_upload, &error))?;
        let material = Material::with_texture([0.42, 0.74, 1.0, 1.0], self.texture)
            .map_err(|error| lang::msg_with_error(lang, s.err_scene_material_validate, &error))?;
        renderer
            .upload_material(self.rig_material, &material)
            .map_err(|error| lang::msg_with_error(lang, s.err_scene_material_upload, &error))?;
        self.rig_preview_uploaded = true;
        self.rig_preview_checksum = Some(checksum);
        self.rig_preview_indices = indices;
        Ok(())
    }

    /// Release all backend resources owned by the scene (called during shutdown).
    pub fn release(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        self.location.release(renderer);
        if self.meshes_uploaded
            || self.texture_uploaded
            || self.materials_uploaded
            || self.rig_preview_uploaded
        {
            let lang = self.lang;
            renderer.release_all().map_err(|error| {
                lang::msg_with_error(lang, lang.s().err_scene_renderer_release, &error)
            })?;
            self.meshes_uploaded = false;
            self.texture_uploaded = false;
            self.materials_uploaded = false;
            self.rig_preview_uploaded = false;
            self.texture_checksum = None;
            self.rig_preview_checksum = None;
            self.rig_preview_indices = 0;
            self.object_albedo = None;
            self.floor_albedo = None;
        }
        Ok(())
    }
}

fn object_albedo(tint: [f32; 3], brightness: f64) -> [f32; 4] {
    let brightness = if brightness.is_finite() {
        brightness.clamp(0.0, 2.0) as f32
    } else {
        0.0
    };
    let channel = |value: f32| -> f32 {
        let tint = if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (tint * brightness).clamp(0.0, 1.0)
    };
    [channel(tint[0]), channel(tint[1]), channel(tint[2]), 1.0]
}

fn texture_checksum(texture: &TextureAsset) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&texture.width.to_le_bytes());
    mix(&texture.height.to_le_bytes());
    mix(&texture.rgba8);
    hash
}

fn mesh_checksum(mesh: &MeshAsset) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut mix_u32 = |value: u32| {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for vertex in &mesh.vertices {
        for value in vertex.position {
            mix_u32(value.to_bits());
        }
        for value in vertex.uv {
            mix_u32(value.to_bits());
        }
    }
    if let Some(normals) = mesh.normals() {
        for normal in normals {
            for value in normal {
                mix_u32(value.to_bits());
            }
        }
    }
    for index in &mesh.indices {
        mix_u32(*index);
    }
    hash
}

#[derive(Clone, Copy)]
struct PhysicalViewport {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
}

fn physical_viewport(
    rect: threetone::ui_core::Rect,
    ppp: f32,
    fb_width: u32,
    fb_height: u32,
) -> Option<PhysicalViewport> {
    if !rect.min.is_finite() || !rect.max.is_finite() || !ppp.is_finite() || ppp <= 0.0 {
        return None;
    }
    let left = (f64::from(rect.min.x) * f64::from(ppp)).round();
    let top = (f64::from(rect.min.y) * f64::from(ppp)).round();
    let right = (f64::from(rect.max.x) * f64::from(ppp)).round();
    let bottom = (f64::from(rect.max.y) * f64::from(ppp)).round();
    if !left.is_finite() || !top.is_finite() || !right.is_finite() || !bottom.is_finite() {
        return None;
    }
    let max_w = f64::from(fb_width);
    let max_h = f64::from(fb_height);
    let left = left.clamp(0.0, max_w);
    let right = right.clamp(0.0, max_w);
    let top = top.clamp(0.0, max_h);
    let bottom = bottom.clamp(0.0, max_h);
    if right <= left || bottom <= top {
        return None;
    }
    let width = (right - left).round() as u32;
    let height = (bottom - top).round() as u32;
    // OpenGL viewport origin is bottom-left; UI coordinates are top-left.
    let gl_y = (f64::from(fb_height) - bottom).round();
    if !gl_y.is_finite() {
        return None;
    }
    Some(PhysicalViewport {
        x: left.round() as i32,
        y: gl_y as i32,
        width,
        height,
    })
}

fn index_count(mesh: &MeshAsset, lang: Lang) -> Result<u32, String> {
    u32::try_from(mesh.indices.len()).map_err(|_| lang.s().err_scene_mesh_indices.to_string())
}

fn make_mesh(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
    lang: Lang,
) -> Result<MeshAsset, String> {
    if positions.len() != normals.len() || positions.len() != uvs.len() {
        return Err(lang.s().err_scene_mesh_arrays.to_string());
    }
    let vertices: Vec<Vertex3> = positions
        .iter()
        .zip(uvs.iter())
        .map(|(position, uv)| Vertex3::new(*position, *uv))
        .collect();
    let mesh = MeshAsset::new(vertices, indices.to_vec()).map_err(|error| {
        lang::msg_with_error(lang, lang.s().err_scene_mesh_validate, &error.to_string())
    })?;
    mesh.with_normals(normals.to_vec()).map_err(|error| {
        lang::msg_with_error(lang, lang.s().err_scene_mesh_normals, &error.to_string())
    })
}

fn build_cube_mesh(lang: Lang) -> Result<MeshAsset, String> {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
    ];
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut uvs = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, corners) in faces {
        let base = positions.len() as u32;
        for corner in corners {
            positions.push(corner);
            normals.push(normal);
            uvs.push(uv[positions.len() % 4]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    make_mesh(&positions, &normals, &uvs, &indices, lang)
}

fn build_sphere_mesh(lang: Lang) -> Result<MeshAsset, String> {
    let segments = SPHERE_SEGMENTS;
    let rings = SPHERE_RINGS;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    for ring in 0..=rings {
        let v = ring as f32 / rings as f32;
        let theta = std::f32::consts::PI * v;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();
        for segment in 0..=segments {
            let u = segment as f32 / segments as f32;
            let phi = 2.0 * std::f32::consts::PI * u;
            let position = [sin_theta * phi.cos(), cos_theta, sin_theta * phi.sin()];
            positions.push(position);
            normals.push(position);
            uvs.push([u, v]);
        }
    }
    let stride = segments + 1;
    let mut indices = Vec::new();
    for ring in 0..rings {
        for segment in 0..segments {
            let a = ring * stride + segment;
            let b = a + stride;
            indices.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    make_mesh(&positions, &normals, &uvs, &indices, lang)
}

fn build_plane_mesh(lang: Lang) -> Result<MeshAsset, String> {
    let positions = [
        [-0.5, 0.0, -0.5],
        [0.5, 0.0, -0.5],
        [0.5, 0.0, 0.5],
        [-0.5, 0.0, 0.5],
    ];
    let normals = [[0.0, 1.0, 0.0]; 4];
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    make_mesh(&positions, &normals, &uvs, &[0, 2, 1, 0, 3, 2], lang)
}

fn build_fallback_texture(lang: Lang) -> Result<TextureAsset, String> {
    let size = FALLBACK_TEXTURE_SIZE;
    let cells = FALLBACK_CHECKER_CELLS;
    let cell_size = (size / cells).max(1);
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let dark = (((x / cell_size) + (y / cell_size)) & 1) == 0;
            if dark {
                rgba.extend_from_slice(&[48, 54, 68, 255]);
            } else {
                rgba.extend_from_slice(&[224, 228, 236, 255]);
            }
        }
    }
    TextureAsset::new(size, size, rgba).map_err(|error| {
        lang::msg_with_error(
            lang,
            lang.s().err_scene_fallback_texture,
            &error.to_string(),
        )
    })
}

fn translation_matrix(x: f32, y: f32, z: f32) -> Mat4 {
    let mut matrix = identity();
    matrix[12] = x;
    matrix[13] = y;
    matrix[14] = z;
    matrix
}

fn scale_matrix(x: f32, y: f32, z: f32) -> Mat4 {
    let mut matrix = [0.0; 16];
    matrix[0] = x;
    matrix[5] = y;
    matrix[10] = z;
    matrix[15] = 1.0;
    matrix
}

fn rotation_y_matrix(angle: f32) -> Mat4 {
    let (sin, cos) = if angle.is_finite() {
        angle.sin_cos()
    } else {
        (0.0, 1.0)
    };
    let mut matrix = identity();
    matrix[0] = cos;
    matrix[2] = -sin;
    matrix[8] = sin;
    matrix[10] = cos;
    matrix
}

fn mat4_mul(left: &Mat4, right: &Mat4) -> Mat4 {
    let mut out = [0.0_f32; 16];
    for column in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0_f32;
            for k in 0..4 {
                sum += left[k * 4 + row] * right[column * 4 + k];
            }
            out[column * 4 + row] = sum;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use threetone::render::Camera;

    struct RecordingRenderer {
        uploaded_meshes: usize,
        uploaded_textures: usize,
        uploaded_materials: usize,
        released: usize,
        submitted: Vec<DrawCommand>,
        fail: Option<String>,
    }

    impl RecordingRenderer {
        fn new() -> Self {
            Self {
                uploaded_meshes: 0,
                uploaded_textures: 0,
                uploaded_materials: 0,
                released: 0,
                submitted: Vec::new(),
                fail: None,
            }
        }
    }

    impl Renderer for RecordingRenderer {
        fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
            Ok(())
        }

        fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
            if let Some(error) = &self.fail {
                return Err(error.clone());
            }
            self.submitted = commands.to_vec();
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            Ok(())
        }

        fn upload_mesh(
            &mut self,
            _handle: ResourceHandle,
            _mesh: &MeshAsset,
        ) -> Result<(), String> {
            self.uploaded_meshes += 1;
            Ok(())
        }

        fn upload_texture(
            &mut self,
            _handle: ResourceHandle,
            _texture: &TextureAsset,
        ) -> Result<(), String> {
            self.uploaded_textures += 1;
            Ok(())
        }

        fn upload_material(
            &mut self,
            _handle: ResourceHandle,
            _material: &Material,
        ) -> Result<(), String> {
            self.uploaded_materials += 1;
            Ok(())
        }

        fn release_resource(&mut self, _handle: ResourceHandle) -> Result<(), String> {
            self.released += 1;
            Ok(())
        }

        fn release_all(&mut self) -> Result<(), String> {
            self.released += 1;
            Ok(())
        }
    }

    fn frame<'a>(
        texture: Option<&'a TextureAsset>,
        rect: Option<threetone::ui_core::Rect>,
    ) -> SceneFrame<'a> {
        SceneFrame {
            framebuffer: [1280, 800],
            viewport_rect: rect,
            pixels_per_point: 1.0,
            background: [0.05, 0.06, 0.08, 1.0],
            eye: [0.0, 2.5, 6.0],
            target: [0.0, 0.6, 0.0],
            phase: 0.4,
            mesh_shape: MeshShape::Cube,
            visible: true,
            tint: [1.0, 0.8, 0.6],
            brightness: 0.8,
            texture,
            location: None,
            rig_preview: None,
        }
    }

    #[test]
    fn scene_records_viewport_bounded_draws_and_uploads_once() {
        let mut scene = ViewportScene::new().unwrap();
        let mut renderer = RecordingRenderer::new();
        let rect = threetone::ui_core::Rect::new(
            threetone::ui_core::Vec2::new(100.0, 80.0),
            threetone::ui_core::Vec2::new(500.0, 360.0),
        )
        .unwrap();
        let texture = scene.fallback_texture.clone();
        scene
            .render(&mut renderer, &frame(Some(&texture), Some(rect)))
            .unwrap();
        assert_eq!(renderer.uploaded_meshes, 3);
        assert_eq!(renderer.uploaded_textures, 1);
        assert_eq!(renderer.uploaded_materials, 2);
        let draws: Vec<&DrawCommand> = renderer
            .submitted
            .iter()
            .filter(|command| matches!(command, DrawCommand::DrawIndexed { .. }))
            .collect();
        assert_eq!(draws.len(), 2);
        let viewports: Vec<(i32, i32, u32, u32)> = renderer
            .submitted
            .iter()
            .filter_map(|command| match command {
                DrawCommand::SetViewport {
                    x,
                    y,
                    width,
                    height,
                } => Some((*x, *y, *width, *height)),
                _ => None,
            })
            .collect();
        // Top-left logical (100,80)..(500,360) maps to bottom-left GL y = 800 - 360.
        assert!(viewports.contains(&(100, 440, 400, 280)));
        assert_eq!(viewports.last().copied(), Some((0, 0, 1280, 800)));
        // Second frame with identical parameters must not re-upload.
        scene
            .render(&mut renderer, &frame(Some(&texture), Some(rect)))
            .unwrap();
        assert_eq!(renderer.uploaded_textures, 1);
        assert_eq!(renderer.uploaded_materials, 2);
        // Changing brightness updates the object material only.
        let mut changed = frame(Some(&texture), Some(rect));
        changed.brightness = 0.4;
        scene.render(&mut renderer, &mut changed).unwrap();
        assert_eq!(renderer.uploaded_materials, 3);
        // Changing texture re-uploads the texture.
        let mut other = texture.clone();
        other.rgba8[0] = other.rgba8[0].wrapping_add(1);
        scene
            .render(&mut renderer, &frame(Some(&other), Some(rect)))
            .unwrap();
        assert_eq!(renderer.uploaded_textures, 2);
        assert!(scene.error().is_none());
    }

    #[test]
    fn scene_handles_missing_viewport_invisible_mesh_and_failures() {
        let mut scene = ViewportScene::new().unwrap();
        let mut renderer = RecordingRenderer::new();
        scene.render(&mut renderer, &frame(None, None)).unwrap();
        assert!(renderer
            .submitted
            .iter()
            .all(|command| !matches!(command, DrawCommand::DrawIndexed { .. })));
        let rect = threetone::ui_core::Rect::new(
            threetone::ui_core::Vec2::new(0.0, 0.0),
            threetone::ui_core::Vec2::new(4.0, 4.0),
        )
        .unwrap();
        scene
            .render(&mut renderer, &frame(None, Some(rect)))
            .unwrap();
        let mut hidden = frame(None, Some(rect));
        hidden.framebuffer = [640, 480];
        hidden.visible = false;
        let larger = threetone::ui_core::Rect::new(
            threetone::ui_core::Vec2::new(10.0, 10.0),
            threetone::ui_core::Vec2::new(400.0, 300.0),
        )
        .unwrap();
        hidden.viewport_rect = Some(larger);
        hidden.mesh_shape = MeshShape::Sphere;
        scene.render(&mut renderer, &hidden).unwrap();
        let draws = renderer
            .submitted
            .iter()
            .filter(|command| matches!(command, DrawCommand::DrawIndexed { .. }))
            .count();
        assert_eq!(draws, 1); // floor only when object is hidden
        renderer.fail = Some("simulated device loss".to_string());
        let error = scene
            .render(&mut renderer, &frame(None, Some(larger)))
            .unwrap_err();
        assert!(error.contains("simulated device loss"));
        assert!(scene.error().is_some());
        let logged = scene.take_log();
        assert!(logged.is_some());
        assert!(scene.take_log().is_none());
        renderer.fail = None;
        scene
            .render(&mut renderer, &frame(None, Some(larger)))
            .unwrap();
        assert!(scene.error().is_none());
        assert!(scene.take_log().is_some());
        let _ = scene.release(&mut renderer).unwrap();
        assert!(renderer.released >= 1);
    }

    #[test]
    fn scene_math_and_albedo_are_finite_and_clamped() {
        let projection = mat4_mul(
            &rotation_y_matrix(std::f32::consts::FRAC_PI_2),
            &scale_matrix(2.0, 2.0, 2.0),
        );
        assert!(projection.iter().all(|value| value.is_finite()));
        let translation = translation_matrix(1.0, 2.0, 3.0);
        let combined = mat4_mul(&translation, &identity());
        assert_eq!(combined[12], 1.0);
        assert_eq!(combined[13], 2.0);
        assert_eq!(combined[14], 3.0);
        assert_eq!(object_albedo([1.5, -1.0, 0.5], 0.5), [0.5, 0.0, 0.25, 1.0]);
        assert_eq!(
            object_albedo([0.5, 0.5, 0.5], f64::NAN),
            [0.0, 0.0, 0.0, 1.0]
        );
        let camera = Camera::default();
        assert_eq!(camera.view().len(), 16);
        let cube = build_cube_mesh(Lang::Ru).unwrap();
        assert_eq!(cube.vertices.len(), 24);
        assert_eq!(cube.indices.len(), 36);
        assert!(cube.has_normals());
        let sphere = build_sphere_mesh(Lang::Ru).unwrap();
        assert_eq!(
            sphere.indices.len(),
            (SPHERE_SEGMENTS * SPHERE_RINGS * 6) as usize
        );
        assert!(sphere.has_normals());
        let plane = build_plane_mesh(Lang::Ru).unwrap();
        assert_eq!(plane.indices.len(), 6);
        let fallback = build_fallback_texture(Lang::Ru).unwrap();
        assert_eq!(fallback.width, FALLBACK_TEXTURE_SIZE);
        assert_eq!(
            fallback.rgba8.len(),
            (FALLBACK_TEXTURE_SIZE * FALLBACK_TEXTURE_SIZE * 4) as usize
        );
    }

    #[test]
    fn viewport_state_orbit_zoom_pan_and_texture_selection() {
        let mut viewport = crate::model::ViewportState::default();
        let eye = viewport.eye();
        assert!(eye.iter().all(|value| value.is_finite()));
        viewport.orbit(50.0, -20.0);
        viewport.zoom(5.0);
        viewport.pan(15.0, -10.0);
        assert!(viewport.distance >= 1.5 && viewport.distance <= 30.0);
        assert!(viewport.eye().iter().all(|value| value.is_finite()));
        let phase = viewport.phase;
        viewport.advance(0.5);
        assert!(viewport.phase > phase);
        viewport.paused = true;
        let frozen = viewport.phase;
        viewport.advance(0.5);
        assert_eq!(viewport.phase, frozen);
        viewport.step();
        assert_ne!(viewport.phase, frozen);
        let tex = TextureAsset::new(1, 1, vec![1, 2, 3, 255]).unwrap();
        viewport.applied.texture = Some(tex.clone());
        viewport.applied.noise = Some(tex);
        viewport.texture_preview = crate::model::TexturePreview::Graph;
        assert!(viewport.active_texture().is_some());
        viewport.texture_preview = crate::model::TexturePreview::Noise;
        assert!(viewport.active_texture().is_some());
        viewport.reset_camera();
        assert!((viewport.yaw - 0.72).abs() < 1e-6);
    }

    #[test]
    fn rig_preview_mesh_uploads_draws_and_reuploads_on_change() {
        let mut scene = ViewportScene::new().unwrap();
        let mut renderer = RecordingRenderer::new();
        let rect = threetone::ui_core::Rect::new(
            threetone::ui_core::Vec2::new(100.0, 80.0),
            threetone::ui_core::Vec2::new(500.0, 360.0),
        )
        .unwrap();
        let mesh = build_plane_mesh(Lang::Ru).unwrap();
        let mut rig_frame = frame(None, Some(rect));
        rig_frame.rig_preview = Some(&mesh);
        scene.render(&mut renderer, &rig_frame).unwrap();
        assert_eq!(renderer.uploaded_meshes, 4);
        assert_eq!(renderer.uploaded_materials, 3);
        let draws = renderer
            .submitted
            .iter()
            .filter(|command| matches!(command, DrawCommand::DrawIndexed { .. }))
            .count();
        assert_eq!(draws, 2); // floor + skinned preview
        scene.render(&mut renderer, &rig_frame).unwrap();
        assert_eq!(renderer.uploaded_meshes, 4);
        assert_eq!(renderer.uploaded_materials, 3);
        let mut changed = mesh.clone();
        changed.vertices[0].position[0] += 0.25;
        let mut changed_frame = frame(None, Some(rect));
        changed_frame.rig_preview = Some(&changed);
        scene.render(&mut renderer, &changed_frame).unwrap();
        assert_eq!(renderer.uploaded_meshes, 5);
        assert_eq!(renderer.uploaded_materials, 4);
        assert!(renderer.released >= 2);
        assert!(scene.error().is_none());
        let _ = scene.release(&mut renderer).unwrap();
        assert!(renderer.released >= 1);
    }
}
