//! Graphics-independent camera math and renderer API contracts.

use std::fmt;

use crate::assets::{MeshAsset, TextureAsset};
use crate::resource::ResourceHandle;

pub type Mat4 = [f32; 16];
pub type Vec3 = [f32; 3];

/// CPU-side material description uploaded to a renderer backend by handle. Backends own
/// the corresponding device objects and must reject stale handles on draw. When a texture
/// handle is present the backend validates that it was uploaded before the material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    pub albedo: [f32; 4],
    pub texture: Option<ResourceHandle>,
}

impl Material {
    pub fn new(albedo: [f32; 4]) -> Result<Self, String> {
        if !albedo.iter().all(|component| component.is_finite()) {
            return Err("material albedo must be finite".into());
        }
        Ok(Self {
            albedo,
            texture: None,
        })
    }

    pub fn with_texture(albedo: [f32; 4], texture: ResourceHandle) -> Result<Self, String> {
        let mut material = Self::new(albedo)?;
        material.texture = Some(texture);
        Ok(material)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CameraError {
    InvalidProjection,
    DegenerateView,
}
impl fmt::Display for CameraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "camera error: {self:?}")
    }
}
impl std::error::Error for CameraError {}

#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    view: Mat4,
    projection: Mat4,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            view: identity(),
            projection: identity(),
        }
    }
}
impl Camera {
    #[must_use]
    pub fn view(&self) -> &Mat4 {
        &self.view
    }
    #[must_use]
    pub fn projection(&self) -> &Mat4 {
        &self.projection
    }

    pub fn set_perspective(
        &mut self,
        fov_y_radians: f32,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Result<(), CameraError> {
        if !fov_y_radians.is_finite()
            || !aspect.is_finite()
            || !near.is_finite()
            || !far.is_finite()
            || fov_y_radians <= 0.0
            || fov_y_radians >= std::f32::consts::PI
            || aspect <= 0.0
            || near <= 0.0
            || far <= near
        {
            return Err(CameraError::InvalidProjection);
        }
        let tangent = (fov_y_radians * 0.5).tan();
        if !tangent.is_finite() || tangent == 0.0 {
            return Err(CameraError::InvalidProjection);
        }
        let mut matrix = [0.0; 16];
        matrix[0] = 1.0 / (aspect * tangent);
        matrix[5] = 1.0 / tangent;
        matrix[10] = -(far + near) / (far - near);
        matrix[11] = -1.0;
        matrix[14] = -(2.0 * far * near) / (far - near);
        self.projection = matrix;
        Ok(())
    }

    pub fn look_at(&mut self, eye: Vec3, center: Vec3, up: Vec3) -> Result<(), CameraError> {
        if !eye
            .iter()
            .chain(center.iter())
            .chain(up.iter())
            .all(|v| v.is_finite())
        {
            return Err(CameraError::DegenerateView);
        }
        let forward = normalize(sub(center, eye)).ok_or(CameraError::DegenerateView)?;
        let side = normalize(cross(forward, up)).ok_or(CameraError::DegenerateView)?;
        let corrected_up = cross(side, forward);
        let mut view = identity();
        view[0] = side[0];
        view[1] = corrected_up[0];
        view[2] = -forward[0];
        view[4] = side[1];
        view[5] = corrected_up[1];
        view[6] = -forward[1];
        view[8] = side[2];
        view[9] = corrected_up[2];
        view[10] = -forward[2];
        view[12] = -dot(side, eye);
        view[13] = -dot(corrected_up, eye);
        view[14] = dot(forward, eye);
        self.view = view;
        Ok(())
    }
}

#[must_use]
pub const fn identity() -> Mat4 {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}
fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize(v: Vec3) -> Option<Vec3> {
    let length = dot(v, v).sqrt();
    if !length.is_finite() || length <= f32::EPSILON {
        None
    } else {
        Some([v[0] / length, v[1] / length, v[2] / length])
    }
}

/// Backend boundary for API integrations such as OpenGL, Vulkan, or a headless test renderer.
///
/// Resource uploads are explicit so a backend can create device objects on its owning
/// thread and validate stale generational handles before every draw. Backends that only
/// need to replay command streams can keep the default error responses.
pub trait Renderer: Send {
    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String>;
    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String>;
    fn end_frame(&mut self) -> Result<(), String>;

    fn upload_mesh(&mut self, _handle: ResourceHandle, _mesh: &MeshAsset) -> Result<(), String> {
        Err("renderer does not support mesh uploads".into())
    }

    fn upload_texture(
        &mut self,
        _handle: ResourceHandle,
        _texture: &TextureAsset,
    ) -> Result<(), String> {
        Err("renderer does not support texture uploads".into())
    }

    fn upload_material(
        &mut self,
        _handle: ResourceHandle,
        _material: &Material,
    ) -> Result<(), String> {
        Err("renderer does not support material uploads".into())
    }

    /// Allocate an offscreen render target (color + depth) addressable through
    /// [`DrawCommand::SetRenderTarget`]. Backends without offscreen support keep the
    /// default error response.
    fn upload_render_target(
        &mut self,
        _handle: ResourceHandle,
        _width: u32,
        _height: u32,
    ) -> Result<(), String> {
        Err("renderer does not support offscreen render targets".into())
    }

    fn release_resource(&mut self, _handle: ResourceHandle) -> Result<(), String> {
        Err("renderer does not support resource release".into())
    }

    /// Release all backend-owned resources on the renderer's owning thread. The native
    /// host calls this after the game loop, including after a loop error.
    fn release_all(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// A boxed backend is itself a renderer, so hosts can own trait-object contexts while
/// using the same generic `GameLoop` as statically typed test renderers. Every method
/// must forward explicitly; the trait defaults would otherwise hide the inner backend.
impl<T: Renderer + ?Sized> Renderer for Box<T> {
    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        (**self).begin_frame(viewport)
    }

    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        (**self).submit(commands)
    }

    fn end_frame(&mut self) -> Result<(), String> {
        (**self).end_frame()
    }

    fn upload_mesh(&mut self, handle: ResourceHandle, mesh: &MeshAsset) -> Result<(), String> {
        (**self).upload_mesh(handle, mesh)
    }

    fn upload_texture(
        &mut self,
        handle: ResourceHandle,
        texture: &TextureAsset,
    ) -> Result<(), String> {
        (**self).upload_texture(handle, texture)
    }

    fn upload_material(
        &mut self,
        handle: ResourceHandle,
        material: &Material,
    ) -> Result<(), String> {
        (**self).upload_material(handle, material)
    }

    fn upload_render_target(
        &mut self,
        handle: ResourceHandle,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        (**self).upload_render_target(handle, width, height)
    }

    fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
        (**self).release_resource(handle)
    }

    fn release_all(&mut self) -> Result<(), String> {
        (**self).release_all()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Renderable {
    pub mesh: ResourceHandle,
    pub material: ResourceHandle,
    pub transform: Mat4,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RenderScene {
    renderables: Vec<Renderable>,
}
impl RenderScene {
    pub fn add(&mut self, renderable: Renderable) {
        self.renderables.push(renderable);
    }
    #[must_use]
    pub fn renderables(&self) -> &[Renderable] {
        &self.renderables
    }
    pub fn clear(&mut self) {
        self.renderables.clear();
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DrawCommand {
    SetRenderTarget(Option<ResourceHandle>),
    SetCamera {
        view: Mat4,
        projection: Mat4,
    },
    SetViewport {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    Clear {
        color: [f32; 4],
        depth: f32,
    },
    DrawIndexed {
        mesh: ResourceHandle,
        material: ResourceHandle,
        model: Mat4,
        index_count: u32,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CommandBufferError {
    AlreadyRecording,
    NotRecording,
    InvalidViewport,
}
impl fmt::Display for CommandBufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "command buffer error: {self:?}")
    }
}
impl std::error::Error for CommandBufferError {}

/// Owned draw command list. Commands carry resource handles rather than borrowed C++
/// pointers, so recording is independent of GPU object lifetimes and API thread rules.
#[derive(Clone, Debug, Default)]
pub struct CommandBuffer {
    recording: bool,
    commands: Vec<DrawCommand>,
}
impl CommandBuffer {
    pub fn begin(&mut self) -> Result<(), CommandBufferError> {
        if self.recording {
            return Err(CommandBufferError::AlreadyRecording);
        }
        self.commands.clear();
        self.recording = true;
        Ok(())
    }
    pub fn end(&mut self) -> Result<(), CommandBufferError> {
        if !self.recording {
            return Err(CommandBufferError::NotRecording);
        }
        self.recording = false;
        Ok(())
    }
    pub fn push(&mut self, command: DrawCommand) -> Result<(), CommandBufferError> {
        if !self.recording {
            return Err(CommandBufferError::NotRecording);
        }
        if matches!(
            &command,
            DrawCommand::SetViewport { width: 0, .. } | DrawCommand::SetViewport { height: 0, .. }
        ) {
            return Err(CommandBufferError::InvalidViewport);
        }
        self.commands.push(command);
        Ok(())
    }
    #[must_use]
    pub fn commands(&self) -> &[DrawCommand] {
        &self.commands
    }
    pub fn execute<R: Renderer>(&self, renderer: &mut R, viewport: [u32; 2]) -> Result<(), String> {
        if self.recording {
            return Err("cannot execute an open command buffer".into());
        }
        renderer.begin_frame(viewport)?;
        let submitted = renderer.submit(&self.commands);
        let ended = renderer.end_frame();
        submitted.and(ended)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn creates_projection_and_view_matrices() {
        let mut camera = Camera::default();
        camera.set_perspective(1.0, 16.0 / 9.0, 0.1, 100.0).unwrap();
        camera
            .look_at([0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap();
        assert!(camera.projection()[0].is_finite());
        assert!((camera.view()[14] - -3.0).abs() < 0.0001);
    }
    #[test]
    fn command_buffer_enforces_recording_lifecycle_and_owns_commands() {
        let mut commands = CommandBuffer::default();
        assert_eq!(commands.end(), Err(CommandBufferError::NotRecording));
        commands.begin().unwrap();
        assert_eq!(
            commands.push(DrawCommand::SetViewport {
                x: 0,
                y: 0,
                width: 0,
                height: 10
            }),
            Err(CommandBufferError::InvalidViewport)
        );
        commands
            .push(DrawCommand::Clear {
                color: [0.0, 0.0, 0.0, 1.0],
                depth: 1.0,
            })
            .unwrap();
        commands.end().unwrap();
        assert_eq!(commands.commands().len(), 1);
    }

    #[test]
    fn rejects_degenerate_camera_without_mutating_previous_view() {
        let mut camera = Camera::default();
        let initial = camera.view;
        assert_eq!(
            camera.look_at([0.0; 3], [0.0; 3], [0.0, 1.0, 0.0]),
            Err(CameraError::DegenerateView)
        );
        assert_eq!(camera.view, initial);
    }
}
