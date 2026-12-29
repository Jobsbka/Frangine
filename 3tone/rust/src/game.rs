//! Backend-independent scene and game-object model for the game-layer migration.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Instant;

use crate::input::{InputBackend, InputSnapshot, InputState};
use crate::profile::FrameProfiler;
use crate::render::Renderer;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform2D {
    pub position: Vec2,
    pub rotation_radians: f32,
    pub scale: Vec2,
}

impl Default for Transform2D {
    fn default() -> Self {
        Self {
            position: Vec2::default(),
            rotation_radians: 0.0,
            scale: Vec2 { x: 1.0, y: 1.0 },
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EntityId(u64);
impl EntityId {
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GameObject {
    id: EntityId,
    name: String,
    transform: Transform2D,
    active: bool,
}

impl GameObject {
    #[must_use]
    pub fn id(&self) -> EntityId {
        self.id
    }
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    #[must_use]
    pub fn transform(&self) -> Transform2D {
        self.transform
    }
    pub fn set_transform(&mut self, transform: Transform2D) {
        self.transform = transform;
    }
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }
    pub fn set_active(&mut self, active: bool) {
        self.active = active;
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SceneError {
    IdExhausted,
    InvalidDeltaTime,
}
impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scene error: {self:?}")
    }
}
impl std::error::Error for SceneError {}

/// Owns objects and provides deterministic iteration independent of renderer APIs.
#[derive(Clone, Debug)]
pub struct Scene {
    objects: BTreeMap<EntityId, GameObject>,
    next_id: u64,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    #[must_use]
    pub fn new() -> Self {
        Self {
            objects: BTreeMap::new(),
            next_id: 1,
        }
    }

    pub fn spawn(&mut self, name: impl Into<String>) -> Result<EntityId, SceneError> {
        let id = EntityId(self.next_id);
        self.next_id = self.next_id.checked_add(1).ok_or(SceneError::IdExhausted)?;
        self.objects.insert(
            id,
            GameObject {
                id,
                name: name.into(),
                transform: Transform2D::default(),
                active: true,
            },
        );
        Ok(id)
    }

    pub fn despawn(&mut self, id: EntityId) -> Option<GameObject> {
        self.objects.remove(&id)
    }
    #[must_use]
    pub fn get(&self, id: EntityId) -> Option<&GameObject> {
        self.objects.get(&id)
    }
    pub fn get_mut(&mut self, id: EntityId) -> Option<&mut GameObject> {
        self.objects.get_mut(&id)
    }
    pub fn objects(&self) -> impl Iterator<Item = &GameObject> {
        self.objects.values()
    }
    pub fn active_objects(&self) -> impl Iterator<Item = &GameObject> {
        self.objects.values().filter(|object| object.active)
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.objects.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Integrate object positions using constant velocity components, rejecting invalid dt.
    /// `velocities` is a caller-owned component store; the scene does not assume a physics API.
    pub fn integrate_positions(
        &mut self,
        velocities: &BTreeMap<EntityId, Vec2>,
        delta_seconds: f32,
    ) -> Result<(), SceneError> {
        if !delta_seconds.is_finite() || delta_seconds < 0.0 {
            return Err(SceneError::InvalidDeltaTime);
        }
        if velocities
            .values()
            .any(|velocity| !velocity.x.is_finite() || !velocity.y.is_finite())
        {
            return Err(SceneError::InvalidDeltaTime);
        }
        for (id, velocity) in velocities {
            if let Some(object) = self.objects.get_mut(id).filter(|object| object.active) {
                object.transform.position.x += velocity.x * delta_seconds;
                object.transform.position.y += velocity.y * delta_seconds;
            }
        }
        Ok(())
    }
}

/// Native host API integration (GLFW/SDL/windowing system). Time is monotonic seconds.
pub trait GameHost: InputBackend {
    fn should_close(&self) -> bool;
    fn time_seconds(&self) -> f64;
    fn framebuffer_size(&self) -> [u32; 2];
    fn present(&mut self) -> Result<(), String>;
}

/// Application callbacks for a portable engine loop.
pub trait GameApplication {
    fn on_init(&mut self) -> Result<(), String>;
    fn on_update(&mut self, delta_seconds: f32, input: &InputSnapshot) -> Result<(), String>;
    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String>;
    fn on_shutdown(&mut self) -> Result<(), String>;
}

#[derive(Clone, Debug, PartialEq)]
pub enum GameLoopError {
    Host(String),
    Application(String),
    InvalidClock,
}
impl fmt::Display for GameLoopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "game loop error: {self:?}")
    }
}
impl std::error::Error for GameLoopError {}

/// Owns frame pacing policy while native host and renderer remain replaceable adapters.
pub struct GameLoop {
    max_delta_seconds: f32,
}
impl Default for GameLoop {
    fn default() -> Self {
        Self {
            max_delta_seconds: 0.25,
        }
    }
}
impl GameLoop {
    pub fn set_max_delta_seconds(&mut self, maximum: f32) -> Result<(), GameLoopError> {
        if !maximum.is_finite() || maximum <= 0.0 {
            return Err(GameLoopError::InvalidClock);
        }
        self.max_delta_seconds = maximum;
        Ok(())
    }

    pub fn run<H: GameHost, A: GameApplication, R: Renderer>(
        &self,
        host: &mut H,
        app: &mut A,
        renderer: &mut R,
    ) -> Result<(), GameLoopError> {
        self.run_profiled(host, app, renderer, None)
    }

    /// Run the loop and record per-phase timings into an allocation-free ring buffer.
    pub fn run_with_profiler<H: GameHost, A: GameApplication, R: Renderer>(
        &self,
        host: &mut H,
        app: &mut A,
        renderer: &mut R,
        profiler: &mut FrameProfiler,
    ) -> Result<(), GameLoopError> {
        self.run_profiled(host, app, renderer, Some(profiler))
    }

    fn run_profiled<H: GameHost, A: GameApplication, R: Renderer>(
        &self,
        host: &mut H,
        app: &mut A,
        renderer: &mut R,
        profiler: Option<&mut FrameProfiler>,
    ) -> Result<(), GameLoopError> {
        app.on_init().map_err(GameLoopError::Application)?;
        let run_result = self.run_frames(host, app, renderer, profiler);
        let shutdown_result = app.on_shutdown().map_err(GameLoopError::Application);
        run_result.and(shutdown_result)
    }

    fn run_frames<H: GameHost, A: GameApplication, R: Renderer>(
        &self,
        host: &mut H,
        app: &mut A,
        renderer: &mut R,
        mut profiler: Option<&mut FrameProfiler>,
    ) -> Result<(), GameLoopError> {
        let mut input = InputState::new();
        let mut previous = host.time_seconds();
        if !previous.is_finite() {
            return Err(GameLoopError::InvalidClock);
        }
        while !host.should_close() {
            let frame_start = Instant::now();
            let snapshot = input.poll(host).map_err(GameLoopError::Host)?;
            let now = host.time_seconds();
            if !now.is_finite() || now < previous {
                return Err(GameLoopError::InvalidClock);
            }
            let delta = (now - previous).min(f64::from(self.max_delta_seconds)) as f32;
            previous = now;
            let input_seconds = frame_start.elapsed().as_secs_f32();

            let update_start = Instant::now();
            app.on_update(delta, &snapshot)
                .map_err(GameLoopError::Application)?;
            let update_seconds = update_start.elapsed().as_secs_f32();

            let render_start = Instant::now();
            renderer
                .begin_frame(host.framebuffer_size())
                .map_err(GameLoopError::Host)?;
            let render_result = app.on_render(renderer).map_err(GameLoopError::Application);
            let end_result = renderer.end_frame().map_err(GameLoopError::Host);
            render_result?;
            end_result?;
            let render_seconds = render_start.elapsed().as_secs_f32();

            let present_start = Instant::now();
            host.present().map_err(GameLoopError::Host)?;
            let present_seconds = present_start.elapsed().as_secs_f32();

            if let Some(profiler) = profiler.as_mut() {
                profiler.record(
                    delta,
                    input_seconds,
                    update_seconds,
                    render_seconds,
                    present_seconds,
                    frame_start.elapsed().as_secs_f32(),
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scene_owns_objects_and_updates_only_active_entities() {
        let mut scene = Scene::new();
        let moving = scene.spawn("moving").unwrap();
        let paused = scene.spawn("paused").unwrap();
        scene.get_mut(paused).unwrap().set_active(false);
        let velocities = BTreeMap::from([
            (moving, Vec2 { x: 3.0, y: -2.0 }),
            (paused, Vec2 { x: 100.0, y: 100.0 }),
        ]);
        scene.integrate_positions(&velocities, 0.5).unwrap();
        assert_eq!(
            scene.get(moving).unwrap().transform().position,
            Vec2 { x: 1.5, y: -1.0 }
        );
        assert_eq!(
            scene.get(paused).unwrap().transform().position,
            Vec2::default()
        );
    }
    #[derive(Default)]
    struct TestHost {
        polls: usize,
        time: f64,
    }
    impl InputBackend for TestHost {
        fn poll_events(&mut self) -> Result<Vec<crate::input::InputEvent>, String> {
            self.polls += 1;
            self.time += 0.016;
            Ok(Vec::new())
        }
    }
    impl GameHost for TestHost {
        fn should_close(&self) -> bool {
            self.polls >= 2
        }
        fn time_seconds(&self) -> f64 {
            self.time
        }
        fn framebuffer_size(&self) -> [u32; 2] {
            [640, 480]
        }
        fn present(&mut self) -> Result<(), String> {
            Ok(())
        }
    }
    struct TestRenderer;
    impl Renderer for TestRenderer {
        fn begin_frame(&mut self, _: [u32; 2]) -> Result<(), String> {
            Ok(())
        }
        fn submit(&mut self, _: &[crate::render::DrawCommand]) -> Result<(), String> {
            Ok(())
        }
        fn end_frame(&mut self) -> Result<(), String> {
            Ok(())
        }
    }
    #[derive(Default)]
    struct TestApp {
        updates: usize,
        shutdowns: usize,
    }
    impl GameApplication for TestApp {
        fn on_init(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn on_update(&mut self, _: f32, _: &InputSnapshot) -> Result<(), String> {
            self.updates += 1;
            Ok(())
        }
        fn on_render(&mut self, _: &mut dyn Renderer) -> Result<(), String> {
            Ok(())
        }
        fn on_shutdown(&mut self) -> Result<(), String> {
            self.shutdowns += 1;
            Ok(())
        }
    }

    #[test]
    fn lifecycle_shuts_down_after_normal_exit() {
        let mut host = TestHost::default();
        let mut app = TestApp::default();
        assert_eq!(
            GameLoop::default().run(&mut host, &mut app, &mut TestRenderer),
            Ok(())
        );
        assert_eq!(app.updates, 2);
        assert_eq!(app.shutdowns, 1);
    }

    #[test]
    fn profiler_records_each_loop_frame() {
        let mut host = TestHost::default();
        let mut app = TestApp::default();
        let mut profiler = FrameProfiler::new();
        assert_eq!(
            GameLoop::default().run_with_profiler(
                &mut host,
                &mut app,
                &mut TestRenderer,
                &mut profiler,
            ),
            Ok(())
        );
        assert_eq!(profiler.len(), 2);
        let summary = profiler.summary();
        assert_eq!(summary.samples, 2);
        assert!(summary.total.average_seconds >= 0.0);
        assert!(summary.render.max_seconds >= summary.render.min_seconds);
        assert_eq!(app.updates, 2);
        assert_eq!(app.shutdowns, 1);
    }

    #[test]
    fn invalid_delta_is_rejected_without_mutation() {
        let mut scene = Scene::new();
        let id = scene.spawn("object").unwrap();
        assert_eq!(
            scene.integrate_positions(&BTreeMap::new(), f32::NAN),
            Err(SceneError::InvalidDeltaTime)
        );
        assert_eq!(scene.get(id).unwrap().transform().position, Vec2::default());
    }
}
