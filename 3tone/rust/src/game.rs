//! Backend-independent scene and game-object model for the game-layer migration.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Instant;

use crate::input::{InputBackend, InputSnapshot, InputState};
use crate::json::{self, JsonError, Value as JsonValue};
use crate::profile::FrameProfiler;
use crate::render::Renderer;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
/// 2D vector or point.
pub struct Vec2 {
    /// Horizontal component.
    pub x: f32,
    /// Vertical component.
    pub y: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// 2D object transform.
pub struct Transform2D {
    /// Position in scene units.
    pub position: Vec2,
    /// Rotation in radians.
    pub rotation_radians: f32,
    /// Per-axis scale factors.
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
/// Stable entity identifier.
pub struct EntityId(u64);
impl EntityId {
    #[must_use]
    /// Return the raw numeric identifier.
    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Debug, PartialEq)]
/// Named scene entity with a 2D transform and active flag.
pub struct GameObject {
    id: EntityId,
    name: String,
    transform: Transform2D,
    active: bool,
}

impl GameObject {
    #[must_use]
    /// Return the entity identifier.
    pub fn id(&self) -> EntityId {
        self.id
    }
    #[must_use]
    /// Return the entity name.
    pub fn name(&self) -> &str {
        &self.name
    }
    #[must_use]
    /// Return the current transform.
    pub fn transform(&self) -> Transform2D {
        self.transform
    }
    /// Replace the transform.
    pub fn set_transform(&mut self, transform: Transform2D) {
        self.transform = transform;
    }
    #[must_use]
    /// Whether the object participates in updates and rendering.
    pub const fn is_active(&self) -> bool {
        self.active
    }
    /// Enable or disable the object.
    pub fn set_active(&mut self, active: bool) {
        self.active = active;
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
/// Errors produced by scene operations and serialization.
pub enum SceneError {
    /// Entity identifier space is exhausted.
    IdExhausted,
    /// Delta time is negative, non-finite, or invalid.
    InvalidDeltaTime,
    /// Scene serialization schema version is not supported.
    UnsupportedSchema(u32),
    /// Serialization or parsing failed.
    Serialization(String),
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
    /// Create an empty scene with identifiers starting at one.
    pub fn new() -> Self {
        Self {
            objects: BTreeMap::new(),
            next_id: 1,
        }
    }

    /// Spawn a new active object and return its identifier.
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

    /// Remove an object by identifier and return it.
    pub fn despawn(&mut self, id: EntityId) -> Option<GameObject> {
        self.objects.remove(&id)
    }
    #[must_use]
    /// Look up an object by identifier.
    pub fn get(&self, id: EntityId) -> Option<&GameObject> {
        self.objects.get(&id)
    }
    /// Look up an object mutably by identifier.
    pub fn get_mut(&mut self, id: EntityId) -> Option<&mut GameObject> {
        self.objects.get_mut(&id)
    }
    /// Iterate over all objects in ascending identifier order.
    pub fn objects(&self) -> impl Iterator<Item = &GameObject> {
        self.objects.values()
    }
    /// Iterate over active objects in ascending identifier order.
    pub fn active_objects(&self) -> impl Iterator<Item = &GameObject> {
        self.objects.values().filter(|object| object.active)
    }
    #[must_use]
    /// Number of objects in the scene.
    pub fn len(&self) -> usize {
        self.objects.len()
    }
    #[must_use]
    /// Whether the scene is empty.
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

    /// Serialize the scene with a versioned, deterministic JSON schema.
    pub fn to_json(&self) -> Result<String, SceneError> {
        let mut document = JsonValue::object();
        insert_json(&mut document, "schema_version", json_number(1.0)?)?;
        insert_json(&mut document, "next_id", json_number(self.next_id as f64)?)?;
        let mut objects = Vec::with_capacity(self.objects.len());
        for object in self.objects.values() {
            let mut record = JsonValue::object();
            insert_json(&mut record, "id", json_number(object.id.get() as f64)?)?;
            insert_json(&mut record, "name", JsonValue::string(&object.name))?;
            let mut transform = JsonValue::object();
            insert_json(
                &mut transform,
                "x",
                json_number(f64::from(object.transform.position.x))?,
            )?;
            insert_json(
                &mut transform,
                "y",
                json_number(f64::from(object.transform.position.y))?,
            )?;
            insert_json(
                &mut transform,
                "rotation",
                json_number(f64::from(object.transform.rotation_radians))?,
            )?;
            insert_json(
                &mut transform,
                "scale_x",
                json_number(f64::from(object.transform.scale.x))?,
            )?;
            insert_json(
                &mut transform,
                "scale_y",
                json_number(f64::from(object.transform.scale.y))?,
            )?;
            insert_json(&mut record, "transform", transform)?;
            insert_json(&mut record, "active", JsonValue::Bool(object.active))?;
            objects.push(record);
        }
        insert_json(&mut document, "objects", JsonValue::Array(objects))?;
        json::to_string_pretty(&document).map_err(json_scene_error)
    }

    /// Load a scene transactionally: invalid schemas, IDs, transforms, or duplicate
    /// objects leave no partial scene behind.
    pub fn from_json(text: &str) -> Result<Self, SceneError> {
        let document = json::parse(text).map_err(json_scene_error)?;
        let root = expect_object(&document, &["schema_version", "next_id", "objects"])?;
        let version = field(root, "schema_version")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| serialization("missing schema_version"))?;
        if version != 1 {
            return Err(SceneError::UnsupportedSchema(
                u32::try_from(version).unwrap_or(u32::MAX),
            ));
        }
        let next_id = field(root, "next_id")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| serialization("missing next_id"))?;
        let records = field(root, "objects")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| serialization("missing objects"))?;
        let mut scene = Scene::new();
        let mut maximum_id = 0_u64;
        for record in records {
            let object = parse_scene_object(record)?;
            let id = object.id.get();
            if id == 0 || scene.objects.insert(object.id, object).is_some() {
                return Err(serialization("object IDs must be unique and nonzero"));
            }
            maximum_id = maximum_id.max(id);
        }
        if next_id == 0 || next_id <= maximum_id {
            return Err(serialization("next_id must exceed every object ID"));
        }
        scene.next_id = next_id;
        Ok(scene)
    }
}

fn json_number(value: f64) -> Result<JsonValue, SceneError> {
    JsonValue::number(value).map_err(json_scene_error)
}
fn insert_json(object: &mut JsonValue, key: &str, value: JsonValue) -> Result<(), SceneError> {
    object.insert(key, value).map_err(json_scene_error)
}
fn json_scene_error(error: JsonError) -> SceneError {
    SceneError::Serialization(error.to_string())
}
fn serialization(message: &str) -> SceneError {
    SceneError::Serialization(message.to_owned())
}
fn expect_object<'a>(
    value: &'a JsonValue,
    allowed: &[&str],
) -> Result<&'a [(String, JsonValue)], SceneError> {
    let entries = value
        .as_object()
        .ok_or_else(|| serialization("expected JSON object"))?;
    for (key, _) in entries {
        if !allowed.contains(&key.as_str()) {
            return Err(serialization(&format!("unknown field {key}")));
        }
    }
    Ok(entries)
}
fn field<'a>(entries: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    entries
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}
fn parse_scene_object(value: &JsonValue) -> Result<GameObject, SceneError> {
    let entries = expect_object(value, &["id", "name", "transform", "active"])?;
    let id = field(entries, "id")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| serialization("invalid object id"))?;
    let name = field(entries, "name")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| serialization("invalid object name"))?;
    let transform_entries = field(entries, "transform")
        .ok_or_else(|| serialization("missing object transform"))
        .and_then(|value| expect_object(value, &["x", "y", "rotation", "scale_x", "scale_y"]))?;
    let number = |key: &str| -> Result<f32, SceneError> {
        let value = field(transform_entries, key)
            .ok_or_else(|| serialization("missing transform component"))?;
        match value {
            JsonValue::Number(number)
                if number.is_finite() && number.abs() <= f64::from(f32::MAX) =>
            {
                Ok(*number as f32)
            }
            _ => Err(serialization("invalid transform component")),
        }
    };
    let active = match field(entries, "active") {
        Some(JsonValue::Bool(active)) => *active,
        _ => return Err(serialization("invalid object active flag")),
    };
    Ok(GameObject {
        id: EntityId(id),
        name: name.to_owned(),
        transform: Transform2D {
            position: Vec2 {
                x: number("x")?,
                y: number("y")?,
            },
            rotation_radians: number("rotation")?,
            scale: Vec2 {
                x: number("scale_x")?,
                y: number("scale_y")?,
            },
        },
        active,
    })
}

/// Native host API integration (GLFW/SDL/windowing system). Time is monotonic seconds.
pub trait GameHost: InputBackend {
    /// Whether the host window requested close.
    fn should_close(&self) -> bool;
    /// Monotonic host time in seconds.
    fn time_seconds(&self) -> f64;
    /// Current framebuffer dimensions in pixels.
    fn framebuffer_size(&self) -> [u32; 2];
    /// Present the frame and advance host time.
    fn present(&mut self) -> Result<(), String>;
}

/// Application callbacks for a portable engine loop.
pub trait GameApplication {
    /// Called once before the first frame.
    fn on_init(&mut self) -> Result<(), String>;
    /// Per-frame simulation callback with clamped delta and input snapshot.
    fn on_update(&mut self, delta_seconds: f32, input: &InputSnapshot) -> Result<(), String>;
    /// Per-frame render callback.
    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String>;
    /// Called once after the loop ends.
    fn on_shutdown(&mut self) -> Result<(), String>;
}

#[derive(Clone, Debug, PartialEq)]
/// Errors reported by the portable game loop.
pub enum GameLoopError {
    /// Host backend error.
    Host(String),
    /// Application callback error.
    Application(String),
    /// Host clock is non-finite or frame delta limit is invalid.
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
    /// Set the maximum clamped frame delta in seconds (finite and positive).
    pub fn set_max_delta_seconds(&mut self, maximum: f32) -> Result<(), GameLoopError> {
        if !maximum.is_finite() || maximum <= 0.0 {
            return Err(GameLoopError::InvalidClock);
        }
        self.max_delta_seconds = maximum;
        Ok(())
    }

    /// Run the game loop until the host requests close.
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

    #[test]
    fn scene_json_round_trip_preserves_ids_transforms_and_next_id() {
        let mut scene = Scene::new();
        let first = scene.spawn("player").unwrap();
        let second = scene.spawn("platform").unwrap();
        scene.despawn(first);
        scene.get_mut(second).unwrap().set_transform(Transform2D {
            position: Vec2 { x: 1.5, y: -2.25 },
            rotation_radians: 0.5,
            scale: Vec2 { x: 2.0, y: 0.5 },
        });
        scene.get_mut(second).unwrap().set_active(false);
        let json = scene.to_json().unwrap();
        let restored = Scene::from_json(&json).unwrap();
        assert_eq!(restored.len(), 1);
        let object = restored.get(second).unwrap();
        assert_eq!(object.name(), "platform");
        assert_eq!(
            object.transform(),
            Transform2D {
                position: Vec2 { x: 1.5, y: -2.25 },
                rotation_radians: 0.5,
                scale: Vec2 { x: 2.0, y: 0.5 },
            }
        );
        assert!(!object.is_active());
        // next_id is preserved, so a new spawn does not reuse the despawned id.
        let mut restored = restored;
        assert_eq!(restored.spawn("next").unwrap().get(), 3);
        assert_eq!(restored.len(), 2);
    }

    #[test]
    fn scene_json_rejects_invalid_documents_atomically() {
        assert!(matches!(
            Scene::from_json("{}"),
            Err(SceneError::Serialization(_))
        ));
        assert!(matches!(
            Scene::from_json(r#"{"schema_version":2,"next_id":1,"objects":[]}"#),
            Err(SceneError::UnsupportedSchema(2))
        ));
        assert!(matches!(
            Scene::from_json(
                r#"{"schema_version":1,"next_id":1,"objects":[{"id":5,"name":"a","transform":{"x":0,"y":0,"rotation":0,"scale_x":1,"scale_y":1},"active":true}]}"#
            ),
            Err(SceneError::Serialization(_))
        ));
        let duplicate = r#"{"schema_version":1,"next_id":3,"objects":[
            {"id":1,"name":"a","transform":{"x":0,"y":0,"rotation":0,"scale_x":1,"scale_y":1},"active":true},
            {"id":1,"name":"b","transform":{"x":0,"y":0,"rotation":0,"scale_x":1,"scale_y":1},"active":true}
        ]}"#;
        assert!(matches!(
            Scene::from_json(duplicate),
            Err(SceneError::Serialization(_))
        ));
        let missing = r#"{"schema_version":1,"next_id":2,"objects":[
            {"id":1,"name":"a","transform":{"x":0,"y":0,"rotation":0,"scale_x":1},"active":true}
        ]}"#;
        assert!(matches!(
            Scene::from_json(missing),
            Err(SceneError::Serialization(_))
        ));
        let unknown = r#"{"schema_version":1,"next_id":1,"objects":[],"extra":1}"#;
        assert!(matches!(
            Scene::from_json(unknown),
            Err(SceneError::Serialization(_))
        ));
    }
}
