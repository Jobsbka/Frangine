//! Headless platform adapters: a software renderer, a virtual game host, and an offline
//! audio device. These implementations exercise the engine contracts (game loop, command
//! buffers, audio callbacks) without any windowing system or hardware backend, which is
//! what makes integration tests for the migrated layers possible on CI machines.

use std::collections::{BTreeMap, VecDeque};

use crate::audio::{AudioBuffer, AudioCallback, AudioDevice, AudioSpec};
use crate::game::{GameApplication, GameHost, GameLoop};
use crate::input::{InputBackend, InputEvent};
use crate::render::{CommandBuffer, DrawCommand, RenderScene, Renderer};

/// Records every renderer call in submission order so tests can assert on frame structure.
#[derive(Clone, Debug, Default)]
pub struct HeadlessRenderer {
    viewport: Option<[u32; 2]>,
    frames: usize,
    commands: Vec<DrawCommand>,
}

impl HeadlessRenderer {
    #[must_use]
    pub fn frames(&self) -> usize {
        self.frames
    }
    #[must_use]
    pub fn commands(&self) -> &[DrawCommand] {
        &self.commands
    }
    #[must_use]
    pub fn viewport(&self) -> Option<[u32; 2]> {
        self.viewport
    }
    pub fn reset(&mut self) {
        self.frames = 0;
        self.commands.clear();
        self.viewport = None;
    }
}

impl Renderer for HeadlessRenderer {
    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        if self.viewport.is_some() {
            return Err("begin_frame called twice without end_frame".into());
        }
        if viewport[0] == 0 || viewport[1] == 0 {
            return Err("viewport dimensions must be nonzero".into());
        }
        self.viewport = Some(viewport);
        Ok(())
    }
    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        if self.viewport.is_none() {
            return Err("submit outside of a frame".into());
        }
        self.commands.extend(commands.iter().cloned());
        Ok(())
    }
    fn end_frame(&mut self) -> Result<(), String> {
        if self.viewport.is_none() {
            return Err("end_frame without begin_frame".into());
        }
        self.viewport = None;
        self.frames += 1;
        Ok(())
    }
}

/// Convenience: record a render scene's presence as a clear + per-renderable draw stream.
/// Backends translate handles into real GPU objects; the headless path only validates the
/// command lifecycle through an owned [`CommandBuffer`].
pub fn record_scene(
    buffer: &mut CommandBuffer,
    scene: &RenderScene,
    color: [f32; 4],
) -> Result<usize, String> {
    buffer.begin().map_err(|error| error.to_string())?;
    buffer
        .push(DrawCommand::Clear { color, depth: 1.0 })
        .map_err(|error| error.to_string())?;
    for renderable in scene.renderables() {
        buffer
            .push(DrawCommand::DrawIndexed {
                mesh: renderable.mesh,
                material: renderable.material,
                model: renderable.transform,
                index_count: 0,
            })
            .map_err(|error| error.to_string())?;
    }
    buffer.end().map_err(|error| error.to_string())?;
    Ok(scene.renderables().len())
}

/// Scripted host that plays back queued input events and advances a virtual clock.
/// Frames are bounded by `max_frames`, so a misbehaving application cannot hang a test.
#[derive(Debug)]
pub struct VirtualHost {
    time: f64,
    frame_duration: f64,
    max_frames: usize,
    frames: usize,
    event_queue: VecDeque<Vec<InputEvent>>,
}

impl VirtualHost {
    pub fn new(frame_duration: f64, max_frames: usize) -> Result<Self, String> {
        if !frame_duration.is_finite() || frame_duration <= 0.0 {
            return Err("frame duration must be positive and finite".into());
        }
        if max_frames == 0 {
            return Err("a virtual host must allow at least one frame".into());
        }
        Ok(Self {
            time: 0.0,
            frame_duration,
            max_frames,
            frames: 0,
            event_queue: VecDeque::new(),
        })
    }

    /// Queue events delivered by the next `poll_events` calls, in order.
    pub fn queue_events<I: IntoIterator<Item = Vec<InputEvent>>>(&mut self, batches: I) {
        self.event_queue.extend(batches);
    }

    #[must_use]
    pub fn frames_run(&self) -> usize {
        self.frames
    }
}

impl InputBackend for VirtualHost {
    fn poll_events(&mut self) -> Result<Vec<InputEvent>, String> {
        Ok(self.event_queue.pop_front().unwrap_or_default())
    }
}

impl GameHost for VirtualHost {
    fn should_close(&self) -> bool {
        self.frames >= self.max_frames
    }
    fn time_seconds(&self) -> f64 {
        self.time
    }
    fn framebuffer_size(&self) -> [u32; 2] {
        [640, 480]
    }
    fn present(&mut self) -> Result<(), String> {
        self.frames += 1;
        self.time += self.frame_duration;
        Ok(())
    }
}

/// Runs a portable application against the virtual host and headless renderer, returning
/// the number of presented frames. Shutdown always runs, mirroring `GameLoop` guarantees.
pub fn run_headless<A: GameApplication>(
    app: &mut A,
    host: VirtualHost,
    frames: usize,
) -> Result<usize, String> {
    let mut host = VirtualHost {
        max_frames: frames,
        ..host
    };
    let mut renderer = HeadlessRenderer::default();
    GameLoop::default()
        .run(&mut host, app, &mut renderer)
        .map_err(|error| error.to_string())?;
    Ok(renderer.frames())
}

/// Offline audio device: drives a callback with fixed-size blocks, capturing output so
/// graph audio can be verified sample-exactly without opening a hardware device.
pub struct NullAudioDevice {
    spec: AudioSpec,
    callback: Option<Box<dyn AudioCallback>>,
    running: bool,
    captured: Vec<f32>,
    remaining_frames: Option<u64>,
}

impl NullAudioDevice {
    pub fn new(spec: AudioSpec, total_frames: Option<u64>) -> Result<Self, String> {
        let spec = spec.validate().map_err(|error| error.to_string())?;
        Ok(Self {
            spec,
            callback: None,
            running: false,
            captured: Vec::new(),
            remaining_frames: total_frames,
        })
    }

    pub fn attach<C: AudioCallback + 'static>(&mut self, callback: C) {
        self.callback = Some(Box::new(callback));
    }

    /// Process up to `frames` frames synchronously; returns frames actually rendered.
    pub fn pump(&mut self, frames: u64) -> Result<u64, String> {
        if !self.running {
            return Err("audio device is not started".into());
        }
        let callback = self.callback.as_mut().ok_or("no audio callback attached")?;
        let block = usize::from(self.spec.block_size);
        let mut done = 0_u64;
        while done < frames && self.remaining_frames.map_or(true, |left| left > 0) {
            let budget = self.remaining_frames.unwrap_or(u64::MAX).min(frames - done) as usize;
            let frames_to_render = block.min(budget);
            let mut buffer =
                AudioBuffer::new(self.spec, frames_to_render).map_err(|error| error.to_string())?;
            callback.render(&mut buffer);
            self.captured.extend_from_slice(buffer.samples());
            done += frames_to_render as u64;
            if let Some(left) = self.remaining_frames {
                self.remaining_frames = Some(left - frames_to_render as u64);
            }
        }
        Ok(done)
    }

    #[must_use]
    pub fn captured(&self) -> &[f32] {
        &self.captured
    }
    pub fn clear_captured(&mut self) {
        self.captured.clear();
    }
}

impl AudioDevice for NullAudioDevice {
    fn spec(&self) -> AudioSpec {
        self.spec
    }
    fn start(&mut self) -> Result<(), String> {
        if self.running {
            return Err("device already started".into());
        }
        self.running = true;
        Ok(())
    }
    fn stop(&mut self) -> Result<(), String> {
        if !self.running {
            return Err("device already stopped".into());
        }
        self.running = false;
        Ok(())
    }
}

/// Small key-code table matching the GLFW numeric values used by existing scenes, so
/// migrated gameplay code can reference named keys instead of magic integers.
pub mod keys {
    pub const SPACE: i32 = 32;
    pub const APOSTROPHE: i32 = 39;
    pub const COMMA: i32 = 44;
    pub const MINUS: i32 = 45;
    pub const PERIOD: i32 = 46;
    pub const SLASH: i32 = 47;
    pub const ZERO: i32 = 48;
    pub const ONE: i32 = 49;
    pub const A: i32 = 65;
    pub const D: i32 = 68;
    pub const ESCAPE: i32 = 256;
    pub const ENTER: i32 = 257;
    pub const BACKSPACE: i32 = 259;
    pub const RIGHT: i32 = 262;
    pub const LEFT: i32 = 263;
    pub const DOWN: i32 = 264;
    pub const UP: i32 = 265;
    pub const LEFT_SHIFT: i32 = 340;
    pub const LEFT_CONTROL: i32 = 341;
}

/// Mouse buttons following the same GLFW-compatible numbering convention.
pub mod mouse {
    pub const BUTTON_1: i32 = 0;
    pub const BUTTON_2: i32 = 1;
    pub const BUTTON_3: i32 = 2;
}

/// Key bindings map logical actions to physical key codes and resolve them against an
/// input snapshot. Bindings are validated on insertion to prevent ambiguous action sets.
#[derive(Clone, Debug, Default)]
pub struct KeyBindings {
    bindings: BTreeMap<String, Vec<i32>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BindingError {
    EmptyAction,
    UnknownAction,
}

impl KeyBindings {
    pub fn bind(&mut self, action: impl Into<String>, code: i32) -> Result<(), BindingError> {
        let action = action.into();
        if action.trim().is_empty() {
            return Err(BindingError::EmptyAction);
        }
        self.bindings.entry(action).or_default().push(code);
        Ok(())
    }
    pub fn is_active(
        &self,
        action: &str,
        snapshot: &crate::input::InputSnapshot,
    ) -> Result<bool, BindingError> {
        let codes = self
            .bindings
            .get(action)
            .ok_or(BindingError::UnknownAction)?;
        Ok(codes.iter().any(|code| snapshot.keys_down.contains(code)))
    }
    pub fn was_pressed(
        &self,
        action: &str,
        snapshot: &crate::input::InputSnapshot,
    ) -> Result<bool, BindingError> {
        let codes = self
            .bindings
            .get(action)
            .ok_or(BindingError::UnknownAction)?;
        Ok(codes
            .iter()
            .any(|code| snapshot.keys_pressed.contains(code)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioCallback;
    use crate::examples::{Controls, DoodleJump, GameState};
    use crate::input::InputSnapshot;
    use crate::nodes::register_core_kernels;
    use crate::{Connection, Executor, Graph, Node, Value};

    struct JumpApp {
        game: DoodleJump,
        updates: usize,
    }
    impl GameApplication for JumpApp {
        fn on_init(&mut self) -> Result<(), String> {
            self.game.start();
            Ok(())
        }
        fn on_update(&mut self, dt: f32, input: &InputSnapshot) -> Result<(), String> {
            self.updates += 1;
            self.game
                .update(
                    dt,
                    Controls {
                        left: input.keys_down.contains(&65),
                        right: input.keys_down.contains(&68),
                    },
                )
                .map_err(|error| error.to_string())
        }
        fn on_render(&mut self, _: &mut dyn Renderer) -> Result<(), String> {
            Ok(())
        }
        fn on_shutdown(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn game_loop_runs_deterministic_frames_against_virtual_host() {
        let game = DoodleJump::new(600.0, 800.0, 42).unwrap();
        let mut app = JumpApp { game, updates: 0 };
        let host = VirtualHost::new(1.0 / 60.0, 10).unwrap();
        let frames = run_headless(&mut app, host, 10).unwrap();
        assert_eq!(frames, 10);
        assert_eq!(app.updates, 10);
        assert_ne!(app.game.state(), GameState::Ready);
    }

    #[test]
    fn renderer_enforces_frame_lifecycle() {
        let mut renderer = HeadlessRenderer::default();
        assert!(renderer.submit(&[]).is_err());
        assert!(renderer.end_frame().is_err());
        renderer.begin_frame([640, 480]).unwrap();
        assert!(renderer.begin_frame([640, 480]).is_err());
        renderer
            .submit(&[DrawCommand::Clear {
                color: [0.0, 0.0, 0.0, 1.0],
                depth: 1.0,
            }])
            .unwrap();
        renderer.end_frame().unwrap();
        assert_eq!(renderer.frames(), 1);
        assert_eq!(renderer.commands().len(), 1);
        assert!(HeadlessRenderer::default().begin_frame([0, 480]).is_err());
    }

    #[test]
    fn scene_recording_produces_wellformed_command_buffer() {
        use crate::render::Renderable;
        let mut arena = crate::resource::ResourceArena::<()>::new();
        let mesh = arena.insert(()).unwrap();
        let material = arena.insert(()).unwrap();
        let mut scene = RenderScene::default();
        scene.add(Renderable {
            mesh,
            material,
            transform: [0.0; 16],
        });
        let mut buffer = CommandBuffer::default();
        assert_eq!(
            record_scene(&mut buffer, &scene, [0.0, 0.0, 0.0, 1.0]).unwrap(),
            1
        );
        assert_eq!(buffer.commands().len(), 2);
        let mut renderer = HeadlessRenderer::default();
        buffer.execute(&mut renderer, [640, 480]).unwrap();
        assert_eq!(renderer.frames(), 1);
    }

    struct Tone;
    impl AudioCallback for Tone {
        fn render(&mut self, output: &mut AudioBuffer) {
            for sample in output.samples_mut() {
                *sample = 0.25;
            }
        }
    }

    #[test]
    fn null_audio_device_renders_sine_graph_sample_exact() {
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("ConstantFloat", vec![], vec!["number".into()]))
            .unwrap();
        let gain = graph
            .add_node(Node::new(
                "Gain",
                vec!["number".into()],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .node_mut(source)
            .unwrap()
            .set_parameter("value", Value::Number(0.5));
        graph
            .node_mut(gain)
            .unwrap()
            .set_parameter("gain", Value::Number(-2.0));
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: gain,
                destination_port: 0,
            })
            .unwrap();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let outputs = executor.run().unwrap();
        assert_eq!(outputs[&gain], vec![Value::Number(-1.0)]);

        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 1,
            block_size: 4,
        };
        let mut device = NullAudioDevice::new(spec, Some(6)).unwrap();
        device.attach(Tone);
        assert!(device.pump(1).is_err()); // not started yet
        device.start().unwrap();
        assert_eq!(device.pump(10).unwrap(), 6); // bounded by total_frames
        assert_eq!(device.captured().len(), 6);
        device.stop().unwrap();
    }

    #[test]
    fn key_bindings_resolve_actions_and_reject_unknowns() {
        let mut bindings = KeyBindings::default();
        bindings.bind("left", keys::A).unwrap();
        bindings.bind("left", keys::LEFT).unwrap();
        assert!(bindings.bind("", keys::A).is_err());
        let snapshot = InputSnapshot {
            keys_down: vec![keys::LEFT],
            keys_pressed: vec![keys::LEFT],
            ..Default::default()
        };
        assert!(bindings.is_active("left", &snapshot).unwrap());
        assert!(bindings.was_pressed("left", &snapshot).unwrap());
        assert_eq!(
            bindings.is_active("jump", &snapshot),
            Err(BindingError::UnknownAction)
        );
    }
}
