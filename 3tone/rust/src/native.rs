//! Native host integration: connects the portable game loop to platform-provided
//! windows, graphics contexts, and audio devices. No platform API is referenced here;
//! every backend enters through the `platform` contracts.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::assets::{MeshAsset, TextureAsset, Vertex3};
use crate::ga::Motor;
use crate::game::{GameApplication, GameHost, GameLoop, GameLoopError};
use crate::input::{ButtonState, InputBackend, InputEvent, InputSnapshot};
use crate::platform::{GraphicsContext, PlatformError, Window};
use crate::profile::FrameProfiler;
use crate::render::{identity, Camera, CommandBuffer, DrawCommand, Material, Renderer};
use crate::resource::{ResourceArena, ResourceHandle};
use crate::skinning::SkinWeights;
use crate::ui_core::UiDrawList;

/// Owns a native render target and runs portable applications against it.
/// Graphics is declared before window so the GPU context is released while its
/// window/device is still alive (Rust drops struct fields in declaration order).
pub struct NativeHost {
    graphics: Box<dyn GraphicsContext>,
    window: Box<dyn Window>,
    started: Instant,
    frames: usize,
    max_frames: Option<usize>,
}

impl NativeHost {
    /// Create a native host from a window and its graphics context, rejecting zero sizes.
    pub fn new(
        window: Box<dyn Window>,
        graphics: Box<dyn GraphicsContext>,
    ) -> Result<Self, PlatformError> {
        let size = window.size();
        if size[0] == 0 || size[1] == 0 {
            return Err(PlatformError::InvalidConfig);
        }
        Ok(Self {
            graphics,
            window,
            started: Instant::now(),
            frames: 0,
            max_frames: None,
        })
    }

    /// Enable/disable relative mouse capture for the owned window.
    pub fn set_cursor_captured(&mut self, captured: bool) -> Result<(), PlatformError> {
        self.window.set_cursor_captured(captured)
    }

    #[must_use]
    /// Whether relative mouse capture is currently enabled.
    pub fn is_cursor_captured(&self) -> bool {
        self.window.is_cursor_captured()
    }

    /// Bound the loop so smoke tests and demos cannot run forever.
    pub fn set_max_frames(&mut self, frames: usize) -> Result<(), PlatformError> {
        if frames == 0 {
            return Err(PlatformError::InvalidConfig);
        }
        self.max_frames = Some(frames);
        Ok(())
    }

    #[must_use]
    /// Number of frames presented by the host.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Run the portable application loop until the window closes or the frame limit is reached.
    pub fn run<A: GameApplication>(&mut self, app: &mut A) -> Result<(), GameLoopError> {
        self.run_profiled(app, None)
    }

    /// Run the host loop and optionally record phase timings into a fixed-size profiler.
    pub fn run_profiled<A: GameApplication>(
        &mut self,
        app: &mut A,
        profiler: Option<&mut FrameProfiler>,
    ) -> Result<(), GameLoopError> {
        let Self {
            window,
            graphics,
            started,
            frames,
            max_frames,
        } = self;
        let mut host = HostView {
            window: &mut **window,
            clock: started,
            frames,
            max_frames: *max_frames,
        };
        let mut renderer = ContextRenderer {
            inner: &mut **graphics,
            present: true,
        };
        let result = match profiler {
            Some(profiler) => {
                GameLoop::default().run_with_profiler(&mut host, app, &mut renderer, profiler)
            }
            None => GameLoop::default().run(&mut host, app, &mut renderer),
        };
        if let Err(cleanup_error) = renderer.release_all() {
            if result.is_ok() {
                return Err(GameLoopError::Host(cleanup_error));
            }
        }
        result
    }
}

/// Borrowed host view. `present` only counts frames; swapping belongs to the renderer so
/// `GameLoop` still owns the begin/submit/end lifecycle.
struct HostView<'a> {
    window: &'a mut dyn Window,
    clock: &'a Instant,
    frames: &'a mut usize,
    max_frames: Option<usize>,
}

/// Whether an event batch contains an F11 key press that should toggle fullscreen.
///
/// The F11 press stays in the returned batch so applications and input listeners still
/// observe it; only the window mode side effect is handled here.
fn should_toggle_fullscreen(events: &[InputEvent]) -> bool {
    events.iter().any(|event| {
        matches!(
            event,
            InputEvent::Key {
                code: crate::headless::keys::F11,
                state: ButtonState::Pressed
            }
        )
    })
}

impl InputBackend for HostView<'_> {
    fn poll_events(&mut self) -> Result<Vec<InputEvent>, String> {
        let events = self
            .window
            .poll_events()
            .map_err(|error| error.to_string())?;
        if should_toggle_fullscreen(&events) {
            let target = !self.window.is_fullscreen();
            self.window
                .set_fullscreen(target)
                .map_err(|error| error.to_string())?;
        }
        Ok(events)
    }
}

impl GameHost for HostView<'_> {
    fn should_close(&self) -> bool {
        !self.window.is_open()
            || self
                .max_frames
                .is_some_and(|maximum| *self.frames >= maximum)
    }

    fn time_seconds(&self) -> f64 {
        self.clock.elapsed().as_secs_f64()
    }

    fn framebuffer_size(&self) -> [u32; 2] {
        self.window.size()
    }

    fn present(&mut self) -> Result<(), String> {
        *self.frames += 1;
        Ok(())
    }
}

/// Renderer view over a graphics context. Swaps the native back buffer on `end_frame`
/// when built with `present = true`.
struct ContextRenderer<'a> {
    inner: &'a mut dyn GraphicsContext,
    present: bool,
}

/// Run `f` with a [`Renderer`] view over a graphics context. Trait upcasting from
/// `dyn GraphicsContext` to `dyn Renderer` is unavailable on the 1.70 MSRV, so this
/// adapter forwards the renderer methods explicitly.
pub fn with_context_renderer<R>(
    context: &mut dyn GraphicsContext,
    present: bool,
    f: impl FnOnce(&mut dyn Renderer) -> R,
) -> R {
    let mut renderer = ContextRenderer {
        inner: context,
        present,
    };
    f(&mut renderer)
}

impl Renderer for ContextRenderer<'_> {
    fn backend_info(&self) -> Option<String> {
        self.inner.backend_info()
    }

    fn framebuffer_size(&self) -> [u32; 2] {
        self.inner.framebuffer_size()
    }

    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        self.inner.begin_frame(viewport)
    }

    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        self.inner.submit(commands)
    }

    fn end_frame(&mut self) -> Result<(), String> {
        self.inner.end_frame()?;
        if self.present {
            self.inner
                .swap_buffers()
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    fn submit_ui(
        &mut self,
        list: &UiDrawList,
        atlases: &BTreeMap<u32, TextureAsset>,
        viewport: [u32; 2],
    ) -> Result<(), String> {
        self.inner.submit_ui(list, atlases, viewport)
    }

    fn upload_mesh(&mut self, handle: ResourceHandle, mesh: &MeshAsset) -> Result<(), String> {
        self.inner.upload_mesh(handle, mesh)
    }

    fn upload_skinned_mesh(
        &mut self,
        handle: ResourceHandle,
        mesh: &MeshAsset,
        weights: &[SkinWeights],
    ) -> Result<(), String> {
        self.inner.upload_skinned_mesh(handle, mesh, weights)
    }

    fn upload_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[Motor],
    ) -> Result<(), String> {
        self.inner.upload_skinned_palette(handle, palette)
    }

    fn update_skinned_palette(
        &mut self,
        handle: ResourceHandle,
        palette: &[Motor],
    ) -> Result<(), String> {
        self.inner.update_skinned_palette(handle, palette)
    }

    fn update_skinned_mesh_vertices(
        &mut self,
        handle: ResourceHandle,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
    ) -> Result<(), String> {
        self.inner
            .update_skinned_mesh_vertices(handle, positions, normals)
    }

    fn upload_texture(
        &mut self,
        handle: ResourceHandle,
        texture: &TextureAsset,
    ) -> Result<(), String> {
        self.inner.upload_texture(handle, texture)
    }

    fn upload_material(
        &mut self,
        handle: ResourceHandle,
        material: &Material,
    ) -> Result<(), String> {
        self.inner.upload_material(handle, material)
    }

    fn upload_render_target(
        &mut self,
        handle: ResourceHandle,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        self.inner.upload_render_target(handle, width, height)
    }

    fn upload_particle_batch(
        &mut self,
        handle: ResourceHandle,
        capacity: usize,
    ) -> Result<(), String> {
        self.inner.upload_particle_batch(handle, capacity)
    }

    fn update_particle_batch(
        &mut self,
        handle: ResourceHandle,
        particles: &[crate::particles::ParticleInstance],
    ) -> Result<(), String> {
        self.inner.update_particle_batch(handle, particles)
    }

    fn release_resource(&mut self, handle: ResourceHandle) -> Result<(), String> {
        self.inner.release_resource(handle)
    }

    fn release_all(&mut self) -> Result<(), String> {
        self.inner.release_all()
    }
}

/// Minimal portable application used by native smoke runs: clears to a slowly shifting
/// colour, proving that window, context, and the command path are all alive.
#[derive(Debug, Default)]
pub struct ClearApp {
    frame: usize,
}

impl GameApplication for ClearApp {
    fn on_init(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn on_update(&mut self, _delta_seconds: f32, _input: &InputSnapshot) -> Result<(), String> {
        self.frame += 1;
        Ok(())
    }

    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        let pulse = (self.frame as f32 * 0.05).sin() * 0.5 + 0.5;
        renderer.submit(&[DrawCommand::Clear {
            color: [0.02 + pulse * 0.10, 0.02, 0.05 + pulse * 0.18, 1.0],
            depth: 1.0,
        }])
    }

    fn on_shutdown(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// A portable demo that exercises the full resource path: uploads a mesh and material,
/// records an owned command buffer, and draws one indexed triangle through the camera.
/// This replaces the clear-only smoke path once renderer backends support resources.
pub struct SceneApp {
    resources: ResourceArena<()>,
    mesh_data: MeshAsset,
    texture_data: TextureAsset,
    material_data: Material,
    mesh: Option<ResourceHandle>,
    texture: Option<ResourceHandle>,
    material: Option<ResourceHandle>,
    camera: Camera,
    commands: CommandBuffer,
    uploaded: bool,
    frame: usize,
}

impl SceneApp {
    /// Create the demo scene application with a triangle mesh, texture, and material.
    pub fn new() -> Result<Self, String> {
        let mesh_data = MeshAsset::new(
            vec![
                Vertex3::new([-0.6, -0.4, 0.0], [0.0, 0.0]),
                Vertex3::new([0.6, -0.4, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 0.6, 0.0], [0.5, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .map_err(|error| error.to_string())?;
        let texture_data = TextureAsset::new(
            2,
            2,
            vec![
                255, 64, 64, 255, 64, 255, 64, 255, 64, 64, 255, 255, 255, 255, 255, 255,
            ],
        )
        .map_err(|error| error.to_string())?;
        Ok(Self {
            resources: ResourceArena::new(),
            mesh_data,
            texture_data,
            material_data: Material::new([1.0, 1.0, 1.0, 1.0])?,
            mesh: None,
            texture: None,
            material: None,
            camera: Camera::default(),
            commands: CommandBuffer::default(),
            uploaded: false,
            frame: 0,
        })
    }

    #[must_use]
    /// Number of frames rendered by the scene application.
    pub fn frame(&self) -> usize {
        self.frame
    }
}

impl SceneApp {
    fn upload_scene(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        if !self.uploaded {
            let mesh = self.mesh.ok_or("scene mesh was not initialized")?;
            let texture = self.texture.ok_or("scene texture was not initialized")?;
            let material = self.material.ok_or("scene material was not initialized")?;
            renderer.upload_mesh(mesh, &self.mesh_data)?;
            renderer.upload_texture(texture, &self.texture_data)?;
            renderer.upload_material(material, &self.material_data)?;
            self.uploaded = true;
        }
        Ok(())
    }

    fn record_commands(
        &mut self,
        target: Option<(ResourceHandle, [u32; 2])>,
    ) -> Result<(), String> {
        self.commands.begin().map_err(|error| error.to_string())?;
        if let Some((target, [width, height])) = target {
            self.commands
                .push(DrawCommand::SetRenderTarget(Some(target)))
                .map_err(|error| error.to_string())?;
            self.commands
                .push(DrawCommand::SetViewport {
                    x: 0,
                    y: 0,
                    width,
                    height,
                })
                .map_err(|error| error.to_string())?;
        }
        self.commands
            .push(DrawCommand::SetCamera {
                view: *self.camera.view(),
                projection: *self.camera.projection(),
            })
            .map_err(|error| error.to_string())?;
        self.commands
            .push(DrawCommand::Clear {
                color: [0.02, 0.02, 0.05, 1.0],
                depth: 1.0,
            })
            .map_err(|error| error.to_string())?;
        self.commands
            .push(DrawCommand::DrawIndexed {
                mesh: self.mesh.ok_or("scene mesh was not initialized")?,
                material: self.material.ok_or("scene material was not initialized")?,
                model: identity(),
                index_count: 3,
            })
            .map_err(|error| error.to_string())?;
        self.commands.end().map_err(|error| error.to_string())
    }

    /// Render the scene into an offscreen render target that was uploaded with
    /// [`Renderer::upload_render_target`]. The target stays bound after submission so the
    /// caller can read it back; submit `DrawCommand::SetRenderTarget(None)` when done.
    pub fn render_to_target(
        &mut self,
        renderer: &mut dyn Renderer,
        target: ResourceHandle,
        viewport: [u32; 2],
    ) -> Result<(), String> {
        self.upload_scene(renderer)?;
        self.record_commands(Some((target, viewport)))?;
        renderer.submit(self.commands.commands())
    }
}

impl GameApplication for SceneApp {
    fn on_init(&mut self) -> Result<(), String> {
        // A new host may own a different renderer, so cached GPU handles are invalid.
        self.uploaded = false;
        self.commands = CommandBuffer::default();
        let mesh = self
            .resources
            .insert(())
            .map_err(|error| error.to_string())?;
        let texture = self
            .resources
            .insert(())
            .map_err(|error| error.to_string())?;
        let material = self
            .resources
            .insert(())
            .map_err(|error| error.to_string())?;
        self.material_data = Material::with_texture([1.0, 1.0, 1.0, 1.0], texture)?;

        self.camera
            .set_perspective(1.0, 4.0 / 3.0, 0.1, 100.0)
            .map_err(|error| error.to_string())?;
        self.camera
            .look_at([0.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .map_err(|error| error.to_string())?;

        self.mesh = Some(mesh);
        self.texture = Some(texture);
        self.material = Some(material);
        Ok(())
    }

    fn on_update(&mut self, _delta_seconds: f32, _input: &InputSnapshot) -> Result<(), String> {
        self.frame += 1;
        Ok(())
    }

    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        self.upload_scene(renderer)?;
        self.record_commands(None)?;
        renderer.submit(self.commands.commands())
    }

    fn on_shutdown(&mut self) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{ButtonState, InputEvent, InputState};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct TestWindow {
        polls: Arc<AtomicUsize>,
        max_frames: usize,
        frames: Arc<AtomicUsize>,
    }

    impl Window for TestWindow {
        fn title(&self) -> &'static str {
            "test"
        }

        fn size(&self) -> [u32; 2] {
            [640, 480]
        }

        fn is_open(&self) -> bool {
            self.frames.load(Ordering::Acquire) < self.max_frames
        }

        fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
            self.polls.fetch_add(1, Ordering::AcqRel);
            // The real window reports closure from its message loop; in this mock each
            // poll is one frame, so advance the same counter `is_open` observes.
            self.frames.fetch_add(1, Ordering::AcqRel);
            Ok(Vec::new())
        }
    }

    struct TestGraphics {
        swaps: Arc<AtomicUsize>,
        active: bool,
    }

    impl Renderer for TestGraphics {
        fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
            if self.active {
                return Err("nested begin_frame".into());
            }
            if viewport[0] == 0 || viewport[1] == 0 {
                return Err("zero viewport".into());
            }
            self.active = true;
            Ok(())
        }

        fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
            if !self.active || commands.is_empty() {
                return Err("invalid submit".into());
            }
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            if !self.active {
                return Err("nested end_frame".into());
            }
            self.active = false;
            Ok(())
        }

        fn submit_ui(
            &mut self,
            _list: &UiDrawList,
            _atlases: &BTreeMap<u32, TextureAsset>,
            viewport: [u32; 2],
        ) -> Result<(), String> {
            if viewport[0] == 0 || viewport[1] == 0 {
                return Err("zero UI viewport".into());
            }
            Ok(())
        }
    }

    impl GraphicsContext for TestGraphics {
        fn swap_buffers(&mut self) -> Result<(), PlatformError> {
            self.swaps.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
    }

    #[test]
    fn context_renderer_forwards_submit_ui() {
        let mut graphics = TestGraphics {
            swaps: Arc::new(AtomicUsize::new(0)),
            active: false,
        };
        let list = UiDrawList::new();
        let atlases = BTreeMap::new();
        let result = with_context_renderer(&mut graphics, false, |renderer| {
            renderer.submit_ui(&list, &atlases, [64, 48])
        });
        assert_eq!(result, Ok(()));
        let error = with_context_renderer(&mut graphics, false, |renderer| {
            renderer.submit_ui(&list, &atlases, [0, 48])
        })
        .unwrap_err();
        assert!(
            error.contains("zero UI viewport"),
            "unexpected error: {error}"
        );
    }

    struct ParticleGraphics {
        uploads: usize,
        updates: usize,
    }

    impl Renderer for ParticleGraphics {
        fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
            Ok(())
        }

        fn submit(&mut self, _commands: &[DrawCommand]) -> Result<(), String> {
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            Ok(())
        }

        fn upload_particle_batch(
            &mut self,
            _handle: ResourceHandle,
            capacity: usize,
        ) -> Result<(), String> {
            if capacity == 0 {
                return Err("particle upload rejected".into());
            }
            self.uploads = self.uploads.saturating_add(1);
            Ok(())
        }

        fn update_particle_batch(
            &mut self,
            _handle: ResourceHandle,
            particles: &[crate::particles::ParticleInstance],
        ) -> Result<(), String> {
            if particles.is_empty() {
                return Err("particle update rejected".into());
            }
            self.updates = self.updates.saturating_add(1);
            Ok(())
        }
    }

    impl GraphicsContext for ParticleGraphics {
        fn swap_buffers(&mut self) -> Result<(), PlatformError> {
            Ok(())
        }
    }

    #[test]
    fn context_renderer_forwards_particle_batches_and_errors() {
        let mut graphics = ParticleGraphics {
            uploads: 0,
            updates: 0,
        };
        let handle = ResourceArena::<()>::new().insert(()).unwrap();
        let particle = crate::particles::ParticleInstance {
            position: [1.0, 2.0, 3.0],
            size: 0.5,
            rotation: 0.25,
            color: [1.0, 0.5, 0.25, 0.75],
        };
        assert_eq!(
            with_context_renderer(&mut graphics, false, |renderer| {
                renderer.upload_particle_batch(handle, 32)
            }),
            Ok(())
        );
        assert_eq!(
            with_context_renderer(&mut graphics, false, |renderer| {
                renderer.update_particle_batch(handle, &[particle])
            }),
            Ok(())
        );
        assert_eq!(graphics.uploads, 1);
        assert_eq!(graphics.updates, 1);

        // Errors from the inner backend are preserved verbatim.
        assert_eq!(
            with_context_renderer(&mut graphics, false, |renderer| {
                renderer.upload_particle_batch(handle, 0)
            }),
            Err("particle upload rejected".into())
        );
        assert_eq!(
            with_context_renderer(&mut graphics, false, |renderer| {
                renderer.update_particle_batch(handle, &[])
            }),
            Err("particle update rejected".into())
        );
        assert_eq!(graphics.uploads, 1);
        assert_eq!(graphics.updates, 1);
    }

    #[test]
    fn native_host_drives_frames_and_swaps() {
        let polls = Arc::new(AtomicUsize::new(0));
        let frames = Arc::new(AtomicUsize::new(0));
        let swaps = Arc::new(AtomicUsize::new(0));
        let window = TestWindow {
            polls: Arc::clone(&polls),
            max_frames: 3,
            frames: Arc::clone(&frames),
        };
        let graphics = TestGraphics {
            swaps: Arc::clone(&swaps),
            active: false,
        };
        let mut host = NativeHost::new(Box::new(window), Box::new(graphics)).unwrap();
        let mut app = ClearApp::default();
        host.run(&mut app).unwrap();

        assert_eq!(host.frames(), 3);
        assert_eq!(polls.load(Ordering::Acquire), 3);
        assert_eq!(swaps.load(Ordering::Acquire), 3);
    }

    #[test]
    fn max_frame_bound_is_respected_even_if_window_stays_open() {
        let polls = Arc::new(AtomicUsize::new(0));
        let frames = Arc::new(AtomicUsize::new(0));
        let swaps = Arc::new(AtomicUsize::new(0));
        let window = TestWindow {
            polls: Arc::clone(&polls),
            max_frames: usize::MAX,
            frames: Arc::clone(&frames),
        };
        let graphics = TestGraphics {
            swaps: Arc::clone(&swaps),
            active: false,
        };
        let mut host = NativeHost::new(Box::new(window), Box::new(graphics)).unwrap();
        host.set_max_frames(2).unwrap();
        let mut app = ClearApp::default();
        host.run(&mut app).unwrap();
        assert_eq!(host.frames(), 2);
        assert_eq!(swaps.load(Ordering::Acquire), 2);
    }

    struct TrackingGraphics {
        swaps: Arc<AtomicUsize>,
        releases: Arc<AtomicUsize>,
        active: bool,
    }

    impl Renderer for TrackingGraphics {
        fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
            if viewport[0] == 0 || viewport[1] == 0 {
                return Err("zero viewport".into());
            }
            self.active = true;
            Ok(())
        }

        fn submit(&mut self, _commands: &[DrawCommand]) -> Result<(), String> {
            if !self.active {
                return Err("submit before begin_frame".into());
            }
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            self.active = false;
            Ok(())
        }

        fn release_all(&mut self) -> Result<(), String> {
            self.releases.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
    }

    impl GraphicsContext for TrackingGraphics {
        fn swap_buffers(&mut self) -> Result<(), PlatformError> {
            self.swaps.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
    }

    struct FailingRenderApp {
        shutdowns: Arc<AtomicUsize>,
    }

    impl GameApplication for FailingRenderApp {
        fn on_init(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn on_update(&mut self, _: f32, _: &InputSnapshot) -> Result<(), String> {
            Ok(())
        }
        fn on_render(&mut self, _: &mut dyn Renderer) -> Result<(), String> {
            Err("simulated device loss during render".into())
        }
        fn on_shutdown(&mut self) -> Result<(), String> {
            self.shutdowns.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
    }

    #[test]
    fn render_failure_shuts_down_application_and_releases_resources() {
        let polls = Arc::new(AtomicUsize::new(0));
        let frames = Arc::new(AtomicUsize::new(0));
        let swaps = Arc::new(AtomicUsize::new(0));
        let releases = Arc::new(AtomicUsize::new(0));
        let shutdowns = Arc::new(AtomicUsize::new(0));
        let window = TestWindow {
            polls,
            max_frames: 5,
            frames,
        };
        let graphics = TrackingGraphics {
            swaps: Arc::clone(&swaps),
            releases: Arc::clone(&releases),
            active: false,
        };
        let mut host = NativeHost::new(Box::new(window), Box::new(graphics)).unwrap();
        let mut app = FailingRenderApp {
            shutdowns: Arc::clone(&shutdowns),
        };
        let result = host.run(&mut app);
        assert!(matches!(result, Err(GameLoopError::Application(_))));
        assert_eq!(shutdowns.load(Ordering::Acquire), 1);
        assert_eq!(releases.load(Ordering::Acquire), 1);
        // `end_frame` still closes the frame before the render error propagates.
        assert_eq!(swaps.load(Ordering::Acquire), 1);
    }

    #[test]
    fn zero_frame_bound_is_rejected() {
        let window = TestWindow {
            polls: Arc::new(AtomicUsize::new(0)),
            max_frames: 1,
            frames: Arc::new(AtomicUsize::new(0)),
        };
        let graphics = TestGraphics {
            swaps: Arc::new(AtomicUsize::new(0)),
            active: false,
        };
        let mut host = NativeHost::new(Box::new(window), Box::new(graphics)).unwrap();
        assert!(host.set_max_frames(0).is_err());
    }

    struct FullscreenWindow {
        fullscreen: bool,
        fail_set: bool,
        set_calls: Vec<bool>,
        events: Vec<InputEvent>,
        size: [u32; 2],
    }

    impl Window for FullscreenWindow {
        fn title(&self) -> &'static str {
            "fullscreen-test"
        }

        fn size(&self) -> [u32; 2] {
            self.size
        }

        fn is_open(&self) -> bool {
            true
        }

        fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
            Ok(std::mem::take(&mut self.events))
        }

        fn set_fullscreen(&mut self, fullscreen: bool) -> Result<(), PlatformError> {
            self.set_calls.push(fullscreen);
            if self.fail_set {
                return Err(PlatformError::Backend("fullscreen denied".into()));
            }
            self.fullscreen = fullscreen;
            Ok(())
        }

        fn is_fullscreen(&self) -> bool {
            self.fullscreen
        }
    }

    fn poll_window(window: &mut dyn Window) -> Result<Vec<InputEvent>, String> {
        let clock = Instant::now();
        let mut frames = 0_usize;
        let mut host = HostView {
            window,
            clock: &clock,
            frames: &mut frames,
            max_frames: None,
        };
        host.poll_events()
    }

    fn key_event(code: i32, state: ButtonState) -> InputEvent {
        InputEvent::Key { code, state }
    }

    #[test]
    fn f11_toggles_fullscreen_and_still_reaches_input() {
        let mut window = FullscreenWindow {
            fullscreen: false,
            fail_set: false,
            set_calls: Vec::new(),
            events: vec![key_event(crate::headless::keys::F11, ButtonState::Pressed)],
            size: [800, 600],
        };

        let events = poll_window(&mut window).unwrap();
        assert_eq!(
            events,
            vec![key_event(crate::headless::keys::F11, ButtonState::Pressed)]
        );
        let snapshot = InputState::new().update(events);
        assert_eq!(snapshot.keys_pressed, vec![crate::headless::keys::F11]);
        assert!(window.fullscreen);
        assert_eq!(window.set_calls, vec![true]);

        window.events = vec![key_event(crate::headless::keys::F11, ButtonState::Pressed)];
        let events = poll_window(&mut window).unwrap();
        assert_eq!(events.len(), 1);
        assert!(!window.fullscreen);
        assert_eq!(window.set_calls, vec![true, false]);

        // A release and unrelated keys must not toggle fullscreen.
        window.events = vec![
            key_event(crate::headless::keys::F11, ButtonState::Released),
            key_event(crate::headless::keys::ESCAPE, ButtonState::Pressed),
        ];
        let events = poll_window(&mut window).unwrap();
        assert_eq!(events.len(), 2);
        assert!(!window.fullscreen);
        assert_eq!(window.set_calls, vec![true, false]);

        let clock = Instant::now();
        let mut frames = 0_usize;
        let host = HostView {
            window: &mut window,
            clock: &clock,
            frames: &mut frames,
            max_frames: None,
        };
        assert_eq!(host.framebuffer_size(), [800, 600]);
    }

    #[test]
    fn f11_fullscreen_error_propagates_without_changing_state() {
        let mut window = FullscreenWindow {
            fullscreen: false,
            fail_set: true,
            set_calls: Vec::new(),
            events: vec![key_event(crate::headless::keys::F11, ButtonState::Pressed)],
            size: [640, 480],
        };
        let error = poll_window(&mut window).unwrap_err();
        assert!(
            error.contains("fullscreen denied"),
            "unexpected error: {error}"
        );
        assert!(!window.fullscreen);
        assert_eq!(window.set_calls, vec![true]);
    }

    struct ForwardingGraphics {
        framebuffer: [u32; 2],
        vertex_updates: usize,
    }

    impl Renderer for ForwardingGraphics {
        fn framebuffer_size(&self) -> [u32; 2] {
            self.framebuffer
        }

        fn begin_frame(&mut self, _viewport: [u32; 2]) -> Result<(), String> {
            Ok(())
        }

        fn submit(&mut self, _commands: &[DrawCommand]) -> Result<(), String> {
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            Ok(())
        }

        fn update_skinned_mesh_vertices(
            &mut self,
            _handle: ResourceHandle,
            positions: &[[f32; 3]],
            normals: &[[f32; 3]],
        ) -> Result<(), String> {
            if positions.len() != normals.len() {
                return Err("mismatched vertex update".into());
            }
            self.vertex_updates += 1;
            Ok(())
        }
    }

    impl GraphicsContext for ForwardingGraphics {
        fn swap_buffers(&mut self) -> Result<(), PlatformError> {
            Ok(())
        }
    }

    #[test]
    fn context_renderer_forwards_framebuffer_size_and_vertex_updates() {
        let mut graphics = ForwardingGraphics {
            framebuffer: [2560, 1440],
            vertex_updates: 0,
        };
        let handle = ResourceArena::<()>::new().insert(()).unwrap();
        assert_eq!(
            with_context_renderer(&mut graphics, false, |renderer| renderer.framebuffer_size()),
            [2560, 1440]
        );
        assert_eq!(
            with_context_renderer(&mut graphics, false, |renderer| {
                renderer.update_skinned_mesh_vertices(
                    handle,
                    &[[0.0, 0.0, 0.0]],
                    &[[0.0, 0.0, 1.0]],
                )
            }),
            Ok(())
        );
        assert_eq!(graphics.vertex_updates, 1);
        assert_eq!(
            with_context_renderer(&mut graphics, false, |renderer| {
                renderer.update_skinned_mesh_vertices(handle, &[[0.0, 0.0, 0.0]], &[])
            }),
            Err("mismatched vertex update".into())
        );
        assert_eq!(graphics.vertex_updates, 1);
    }
}
