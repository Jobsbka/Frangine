use std::path::{Path, PathBuf};

use threetone::game::{PlaytestRunner, PlaytestState, Scene, Vec2};

/// Relative scene path inside a project directory.
pub const SCENE_RELATIVE_PATH: &str = "scenes/game.ogon";
/// Relative playtest save-state path inside a project directory.
pub const STATE_RELATIVE_PATH: &str = "saves/playtest.ogon";
/// Default deterministic fixed step (60 Hz).
pub const DEFAULT_FIXED_DT: f32 = 1.0 / 60.0;
/// Maximum fixed simulation steps processed in one editor frame.
pub const MAX_STEPS_PER_FRAME: u32 = 8;
/// Velocity change applied by one input nudge (scene units / second).
pub const VELOCITY_STEP: f32 = 1.0;
/// Maximum absolute velocity component accepted from UI nudges.
pub const MAX_VELOCITY_COMPONENT: f32 = 10_000.0;
/// Fixed-step presets exposed by the UI.
pub const FIXED_DT_PRESETS: [f32; 3] = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 120.0];

/// Play/Test panel state for the editor.
///
/// The panel owns a 2D `Scene` and an optional `PlaytestRunner` session.
/// File operations are transactional: load/parse errors do not mutate the
/// current scene/session.
#[derive(Clone, Debug)]
pub struct PlaytestUiState {
    scene: Scene,
    runner: Option<PlaytestRunner>,
    selected_object: usize,
    paused: bool,
    fixed_dt: f32,
    accumulator: f32,
    status: String,
    last_error: Option<String>,
    last_scene_path: Option<PathBuf>,
    last_state_path: Option<PathBuf>,
}

impl Default for PlaytestUiState {
    fn default() -> Self {
        Self::new()
    }
}

impl PlaytestUiState {
    /// Creates a state with a deterministic demo scene (no runner).
    #[must_use]
    pub fn new() -> Self {
        let scene = demo_scene();
        Self {
            scene,
            runner: None,
            selected_object: 0,
            paused: true,
            fixed_dt: DEFAULT_FIXED_DT,
            accumulator: 0.0,
            status: String::new(),
            last_error: None,
            last_scene_path: None,
            last_state_path: None,
        }
    }

    /// Returns the current scene (runner scene when a session exists).
    #[must_use]
    pub fn scene(&self) -> &Scene {
        match &self.runner {
            Some(runner) => runner.scene(),
            None => &self.scene,
        }
    }

    /// Returns the active runner, if any.
    #[must_use]
    pub fn runner(&self) -> Option<&PlaytestRunner> {
        self.runner.as_ref()
    }

    /// Returns whether a play session exists and is currently running.
    #[must_use]
    pub fn is_playing(&self) -> bool {
        self.runner.is_some() && !self.paused
    }

    /// Returns whether a session exists but is paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.runner.is_some() && self.paused
    }

    /// Returns whether a session exists.
    #[must_use]
    pub fn has_session(&self) -> bool {
        self.runner.is_some()
    }

    #[must_use]
    pub fn selected_object(&self) -> usize {
        self.selected_object
    }

    #[must_use]
    pub fn fixed_dt(&self) -> f32 {
        self.fixed_dt
    }

    #[must_use]
    pub fn status(&self) -> &str {
        &self.status
    }

    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn set_status(&mut self, status: impl Into<String>) {
        self.status = status.into();
        self.last_error = None;
    }

    pub fn set_error(&mut self, status: impl Into<String>, err: impl Into<String>) {
        self.status = status.into();
        self.last_error = Some(err.into());
    }

    fn clamp_selection(&mut self) {
        let count = self.scene().len();
        if count == 0 {
            self.selected_object = 0;
        } else if self.selected_object >= count {
            self.selected_object = count - 1;
        }
    }

    pub fn select_object(&mut self, index: usize) {
        self.selected_object = index;
        self.clamp_selection();
    }

    /// Returns the selected object snapshot (id, name, position, velocity, active).
    #[must_use]
    pub fn selected_object_info(&self) -> Option<SelectedObjectInfo> {
        let scene = self.scene();
        let object = scene.objects().nth(self.selected_object)?;
        Some(SelectedObjectInfo {
            id: object.id().get(),
            name: object.name().to_string(),
            position: [object.transform().position.x, object.transform().position.y],
            velocity: [object.velocity().x, object.velocity().y],
            active: object.is_active(),
        })
    }

    /// Returns a stable list of scene objects for UI display.
    #[must_use]
    pub fn object_rows(&self) -> Vec<ObjectRow> {
        self.scene()
            .objects()
            .map(|object| ObjectRow {
                id: object.id().get(),
                name: object.name().to_string(),
                position: [object.transform().position.x, object.transform().position.y],
                velocity: [object.velocity().x, object.velocity().y],
                active: object.is_active(),
            })
            .collect()
    }

    /// Replaces the current scene with a deterministic demo scene and stops session.
    pub fn create_demo_scene(&mut self) {
        self.scene = demo_scene();
        self.runner = None;
        self.paused = true;
        self.accumulator = 0.0;
        self.selected_object = 0;
        self.set_status("Demo scene created");
    }

    /// Loads a scene from `<project_dir>/scenes/game.ogon`.
    ///
    /// On error the current scene/session are left unchanged.
    pub fn load_scene_from_project(&mut self, project_dir: &Path) {
        let path = project_dir.join(SCENE_RELATIVE_PATH);
        match Scene::load_from_file(&path) {
            Ok(scene) => {
                self.scene = scene;
                self.runner = None;
                self.paused = true;
                self.accumulator = 0.0;
                self.clamp_selection();
                self.last_scene_path = Some(path.clone());
                self.set_status(format!("Scene loaded: {}", path.display()));
            }
            Err(err) => {
                self.set_error(
                    format!("Scene load failed: {}", path.display()),
                    err.to_string(),
                );
            }
        }
    }

    /// Saves the current scene to `<project_dir>/scenes/game.ogon` atomically.
    pub fn save_scene_to_project(&mut self, project_dir: &Path) {
        let path = project_dir.join(SCENE_RELATIVE_PATH);
        let scene = match &self.runner {
            Some(runner) => runner.scene().clone(),
            None => self.scene.clone(),
        };
        match scene.save_to_file(&path) {
            Ok(()) => {
                self.last_scene_path = Some(path.clone());
                self.set_status(format!("Scene saved: {}", path.display()));
            }
            Err(err) => {
                self.set_error(
                    format!("Scene save failed: {}", path.display()),
                    err.to_string(),
                );
            }
        }
    }

    /// Loads playtest state from `<project_dir>/saves/playtest.ogon`.
    ///
    /// On error the current session/scene are left unchanged.
    pub fn load_state_from_project(&mut self, project_dir: &Path) {
        let path = project_dir.join(STATE_RELATIVE_PATH);
        match PlaytestState::load_from_file(&path) {
            Ok(state) => {
                // Transactional restore: build a new runner/state first.
                let scene = match Scene::restore_playtest(&state) {
                    Ok(scene) => scene,
                    Err(err) => {
                        self.set_error(
                            format!("State load failed: {}", path.display()),
                            err.to_string(),
                        );
                        return;
                    }
                };
                let mut runner = match PlaytestRunner::new(scene, state.seed()) {
                    Ok(runner) => runner,
                    Err(err) => {
                        self.set_error(
                            format!("State load failed: {}", path.display()),
                            err.to_string(),
                        );
                        return;
                    }
                };
                if let Err(err) = runner.restore(&state) {
                    self.set_error(
                        format!("State load failed: {}", path.display()),
                        err.to_string(),
                    );
                    return;
                }
                self.scene = runner.scene().clone();
                self.runner = Some(runner);
                self.paused = true;
                self.accumulator = 0.0;
                self.clamp_selection();
                self.last_state_path = Some(path.clone());
                self.set_status(format!("State loaded: {}", path.display()));
            }
            Err(err) => {
                self.set_error(
                    format!("State load failed: {}", path.display()),
                    err.to_string(),
                );
            }
        }
    }

    /// Saves playtest state to `<project_dir>/saves/playtest.ogon` atomically.
    pub fn save_state_to_project(&mut self, project_dir: &Path) {
        let Some(runner) = &self.runner else {
            self.set_error(
                "State save failed".to_string(),
                "no active playtest session".to_string(),
            );
            return;
        };
        let path = project_dir.join(STATE_RELATIVE_PATH);
        let snapshot = match runner.snapshot() {
            Ok(snapshot) => snapshot,
            Err(err) => {
                self.set_error(
                    format!("State save failed: {}", path.display()),
                    err.to_string(),
                );
                return;
            }
        };
        match snapshot.save_to_file(&path) {
            Ok(()) => {
                self.last_state_path = Some(path.clone());
                self.set_status(format!("State saved: {}", path.display()));
            }
            Err(err) => {
                self.set_error(
                    format!("State save failed: {}", path.display()),
                    err.to_string(),
                );
            }
        }
    }
}
impl PlaytestUiState {
    /// Starts a new play session from the current scene (resets time/steps).
    pub fn start(&mut self) {
        let scene = match &self.runner {
            Some(runner) => runner.scene().clone(),
            None => self.scene.clone(),
        };
        match PlaytestRunner::new(scene, 0) {
            Ok(runner) => {
                self.scene = runner.scene().clone();
                self.runner = Some(runner);
                self.paused = false;
                self.accumulator = 0.0;
                self.clamp_selection();
                self.set_status("Playtest started");
            }
            Err(err) => {
                self.set_error("Playtest start failed".to_string(), err.to_string());
            }
        }
    }

    /// Stops the session and keeps the current scene.
    pub fn stop(&mut self) {
        if let Some(runner) = self.runner.take() {
            self.scene = runner.scene().clone();
        }
        self.paused = true;
        self.accumulator = 0.0;
        self.clamp_selection();
        self.set_status("Playtest stopped");
    }

    /// Resets to a fresh session from the current scene (time/steps = 0), paused.
    pub fn reset(&mut self) {
        let scene = match &self.runner {
            Some(runner) => runner.scene().clone(),
            None => self.scene.clone(),
        };
        match PlaytestRunner::new(scene, 0) {
            Ok(runner) => {
                self.scene = runner.scene().clone();
                self.runner = Some(runner);
                self.paused = true;
                self.accumulator = 0.0;
                self.clamp_selection();
                self.set_status("Playtest reset");
            }
            Err(err) => {
                self.set_error("Playtest reset failed".to_string(), err.to_string());
            }
        }
    }

    pub fn pause(&mut self) {
        if self.runner.is_some() {
            self.paused = true;
            self.set_status("Playtest paused");
        }
    }

    pub fn resume(&mut self) {
        if self.runner.is_none() {
            self.start();
            return;
        }
        self.paused = false;
        self.set_status("Playtest resumed");
    }

    pub fn toggle_pause(&mut self) {
        if self.runner.is_none() {
            self.start();
        } else if self.paused {
            self.resume();
        } else {
            self.pause();
        }
    }

    /// Performs one fixed step (creates a paused session if needed).
    pub fn step_once(&mut self) {
        if self.runner.is_none() {
            let scene = self.scene.clone();
            match PlaytestRunner::new(scene, 0) {
                Ok(runner) => {
                    self.scene = runner.scene().clone();
                    self.runner = Some(runner);
                    self.paused = true;
                    self.accumulator = 0.0;
                }
                Err(err) => {
                    self.set_error("Playtest step failed".to_string(), err.to_string());
                    return;
                }
            }
        }
        let dt = self.fixed_dt;
        let Some(runner) = self.runner.as_mut() else {
            return;
        };
        match runner.step_fixed(dt) {
            Ok(()) => {
                self.set_status("Playtest stepped");
            }
            Err(err) => {
                self.set_error("Playtest step failed".to_string(), err.to_string());
            }
        }
    }

    /// Selects the next fixed-dt preset.
    pub fn cycle_fixed_dt(&mut self) {
        let mut idx = 0usize;
        let mut best = f32::MAX;
        for (i, value) in FIXED_DT_PRESETS.iter().copied().enumerate() {
            let d = (value - self.fixed_dt).abs();
            if d < best {
                best = d;
                idx = i;
            }
        }
        let next = (idx + 1) % FIXED_DT_PRESETS.len();
        self.fixed_dt = FIXED_DT_PRESETS[next];
        self.accumulator = 0.0;
        self.set_status(format!("Fixed dt: {:.4} s", self.fixed_dt));
    }

    /// Advances simulation by `dt` seconds using a fixed-step accumulator.
    ///
    /// No-op when paused or when there is no session. Limits steps per frame.
    pub fn tick(&mut self, dt: f32) {
        if !self.is_playing() {
            return;
        }
        if !dt.is_finite() || dt < 0.0 {
            self.paused = true;
            self.set_error(
                "Playtest tick failed".to_string(),
                "invalid frame dt".to_string(),
            );
            return;
        }
        // Clamp large frame dt to avoid spiral of death while remaining deterministic.
        let frame_dt = if dt > 0.25 { 0.25 } else { dt };
        self.accumulator += frame_dt;
        let mut steps = 0u32;
        while self.accumulator >= self.fixed_dt && steps < MAX_STEPS_PER_FRAME {
            let fixed_dt = self.fixed_dt;
            let Some(runner) = self.runner.as_mut() else {
                return;
            };
            match runner.step_fixed(fixed_dt) {
                Ok(()) => {
                    self.accumulator -= fixed_dt;
                    steps += 1;
                }
                Err(err) => {
                    self.paused = true;
                    self.accumulator = 0.0;
                    self.set_error("Playtest tick failed".to_string(), err.to_string());
                    return;
                }
            }
        }
        if steps == MAX_STEPS_PER_FRAME && self.accumulator >= self.fixed_dt {
            // Drop excess accumulated time to keep the editor responsive.
            self.accumulator = 0.0;
        }
    }

    /// Applies a velocity nudge to the selected object. Only effective while playing.
    ///
    /// Returns `true` if the input was consumed/applied.
    pub fn nudge_selected_velocity(&mut self, dx: f32, dy: f32) -> bool {
        if !self.is_playing() {
            return false;
        }
        if !dx.is_finite() || !dy.is_finite() {
            self.set_error(
                "Playtest input failed".to_string(),
                "invalid velocity delta".to_string(),
            );
            return false;
        }
        let index = self.selected_object;
        let Some(runner) = self.runner.as_mut() else {
            return false;
        };
        let Some(target_id) = runner
            .scene()
            .objects()
            .nth(index)
            .map(threetone::game::GameObject::id)
        else {
            self.set_error(
                "Playtest input failed".to_string(),
                "no selected object".to_string(),
            );
            return false;
        };
        let Some(object) = runner.scene_mut().get_mut(target_id) else {
            self.set_error(
                "Playtest input failed".to_string(),
                "selected object missing".to_string(),
            );
            return false;
        };
        let current = object.velocity();
        let next = Vec2 {
            x: clamp_velocity_component(current.x + dx * VELOCITY_STEP),
            y: clamp_velocity_component(current.y + dy * VELOCITY_STEP),
        };
        object.set_velocity(next);
        true
    }
}
/// Snapshot of selected object info for UI.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedObjectInfo {
    pub id: u64,
    pub name: String,
    pub position: [f32; 2],
    pub velocity: [f32; 2],
    pub active: bool,
}

/// Row info for object list UI.
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectRow {
    pub id: u64,
    pub name: String,
    pub position: [f32; 2],
    pub velocity: [f32; 2],
    pub active: bool,
}

fn clamp_velocity_component(value: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    value.clamp(-MAX_VELOCITY_COMPONENT, MAX_VELOCITY_COMPONENT)
}

/// Builds a deterministic demo 2D scene for Play mode.
///
/// The scene is not written to disk automatically.
#[must_use]
pub fn demo_scene() -> Scene {
    let mut scene = Scene::new();
    // Deterministic IDs by insertion order (Scene assigns 1,2,3...).
    if let Ok(id) = scene.spawn("Player") {
        if let Some(obj) = scene.get_mut(id) {
            obj.set_transform(threetone::game::Transform2D {
                position: Vec2 { x: 0.0, y: 0.0 },
                rotation_radians: 0.0,
                scale: Vec2 { x: 1.0, y: 1.0 },
            });
            obj.set_velocity(Vec2 { x: 1.5, y: 0.0 });
        }
    }
    if let Ok(id) = scene.spawn("Enemy") {
        if let Some(obj) = scene.get_mut(id) {
            obj.set_transform(threetone::game::Transform2D {
                position: Vec2 { x: 6.0, y: 2.0 },
                rotation_radians: 0.0,
                scale: Vec2 { x: 1.0, y: 1.0 },
            });
            obj.set_velocity(Vec2 { x: -0.75, y: 0.25 });
        }
    }
    if let Ok(id) = scene.spawn("Coin") {
        if let Some(obj) = scene.get_mut(id) {
            obj.set_transform(threetone::game::Transform2D {
                position: Vec2 { x: 2.0, y: -2.0 },
                rotation_radians: 0.0,
                scale: Vec2 { x: 0.5, y: 0.5 },
            });
            obj.set_velocity(Vec2 { x: 0.0, y: 0.5 });
        }
    }
    scene
}

/// Returns the canonical scene path for a project.
#[cfg(test)]
#[must_use]
pub fn project_scene_path(project_dir: &Path) -> PathBuf {
    project_dir.join(SCENE_RELATIVE_PATH)
}

/// Returns the canonical playtest-state path for a project.
#[cfg(test)]
#[must_use]
pub fn project_state_path(project_dir: &Path) -> PathBuf {
    project_dir.join(STATE_RELATIVE_PATH)
}
const KEY_W: i32 = 87;
const KEY_A: i32 = 65;
const KEY_S: i32 = 83;
const KEY_D: i32 = 68;
const KEY_LEFT: i32 = 263;
const KEY_RIGHT: i32 = 262;
const KEY_UP: i32 = 265;
const KEY_DOWN: i32 = 264;
const KEY_ESCAPE: i32 = 256;

impl PlaytestUiState {
    /// Handles play-mode input.
    ///
    /// Returns `true` when the input was consumed by playtest mode.
    /// In Play mode, WASD/arrows nudge the selected object's velocity and
    /// Esc pauses the session.
    pub fn handle_play_input(&mut self, snapshot: &threetone::input::InputSnapshot) -> bool {
        if !self.is_playing() {
            return false;
        }
        let pressed = |code: i32| snapshot.keys_pressed.contains(&code);
        if pressed(KEY_ESCAPE) {
            self.pause();
            return true;
        }

        let mut consumed = false;
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        if pressed(KEY_A) || pressed(KEY_LEFT) {
            dx -= 1.0;
            consumed = true;
        }
        if pressed(KEY_D) || pressed(KEY_RIGHT) {
            dx += 1.0;
            consumed = true;
        }
        // Screen-space Y grows downward in preview; W/Up means "up" (negative Y).
        if pressed(KEY_W) || pressed(KEY_UP) {
            dy -= 1.0;
            consumed = true;
        }
        if pressed(KEY_S) || pressed(KEY_DOWN) {
            dy += 1.0;
            consumed = true;
        }
        if dx != 0.0 || dy != 0.0 {
            let _ = self.nudge_selected_velocity(dx, dy);
        }
        consumed
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "threetone-playtest-ui-{name}-{}-{nonce}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_file(path: &Path, text: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, text).expect("write file");
    }

    #[test]
    fn demo_scene_is_deterministic_and_valid() {
        let a = demo_scene();
        let b = demo_scene();
        assert_eq!(a.to_ogon_string().unwrap(), b.to_ogon_string().unwrap());
        assert_eq!(a.len(), 3);
        let names: Vec<String> = a.objects().map(|o| o.name().to_string()).collect();
        assert_eq!(
            names,
            vec![
                "Player".to_string(),
                "Enemy".to_string(),
                "Coin".to_string()
            ]
        );
        let player = a.objects().next().unwrap();
        assert!((player.velocity().x - 1.5).abs() < 0.0001);
    }

    #[test]
    fn load_save_scene_roundtrip_and_errors_are_transactional() {
        let dir = temp_dir("scene-roundtrip");
        let mut ui = PlaytestUiState::new();
        ui.create_demo_scene();
        ui.save_scene_to_project(&dir);
        let scene_path = project_scene_path(&dir);
        assert!(scene_path.is_file());
        let saved = fs::read_to_string(&scene_path).unwrap();

        let mut other = PlaytestUiState::new();
        other.load_scene_from_project(&dir);
        assert_eq!(other.scene().to_ogon_string().unwrap(), saved);
        assert!(other.last_error().is_none());

        // broken/JSON => status, no mutation
        let before = other.scene().to_ogon_string().unwrap();
        write_file(&scene_path, "{ not json");
        other.load_scene_from_project(&dir);
        assert!(other.last_error().is_some());
        assert_eq!(other.scene().to_ogon_string().unwrap(), before);

        write_file(&scene_path, "OGON bad");
        other.load_scene_from_project(&dir);
        assert!(other.last_error().is_some());
        assert_eq!(other.scene().to_ogon_string().unwrap(), before);

        // missing
        let missing_dir = temp_dir("missing-scene");
        let mut missing = PlaytestUiState::new();
        let before_missing = missing.scene().to_ogon_string().unwrap();
        missing.load_scene_from_project(&missing_dir);
        assert!(missing.last_error().is_some());
        assert_eq!(missing.scene().to_ogon_string().unwrap(), before_missing);

        // oversized
        let huge = "x".repeat(16 * 1024 * 1024 + 1);
        write_file(&scene_path, &huge);
        let mut huge_ui = PlaytestUiState::new();
        let before_huge = huge_ui.scene().to_ogon_string().unwrap();
        huge_ui.load_scene_from_project(&dir);
        assert!(huge_ui.last_error().is_some());
        assert_eq!(huge_ui.scene().to_ogon_string().unwrap(), before_huge);

        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(missing_dir);
    }

    #[test]
    fn start_pause_resume_step_tick_are_deterministic() {
        let mut a = PlaytestUiState::new();
        a.create_demo_scene();
        a.start();
        assert!(a.is_playing());
        a.tick(1.0 / 30.0); // should do 2 fixed steps at 60hz
        a.pause();
        assert!(a.is_paused());
        let paused = a.scene().to_ogon_string().unwrap();
        a.tick(1.0);
        assert_eq!(a.scene().to_ogon_string().unwrap(), paused);
        a.resume();
        assert!(a.is_playing());
        a.step_once();
        let after_step = a.scene().to_ogon_string().unwrap();
        assert_ne!(after_step, paused);

        // determinism: same start + same ticks => same OGON
        let mut b = PlaytestUiState::new();
        b.create_demo_scene();
        b.start();
        b.tick(1.0 / 30.0);
        b.pause();
        assert_eq!(b.scene().to_ogon_string().unwrap(), paused);
        b.resume();
        b.step_once();
        assert_eq!(b.scene().to_ogon_string().unwrap(), after_step);
    }

    #[test]
    fn tick_limits_steps_per_frame_and_reports_dt_error() {
        let mut ui = PlaytestUiState::new();
        ui.create_demo_scene();
        ui.start();
        // Huge dt should be clamped/limited; not infinite loop.
        ui.tick(10.0);
        // MAX_STEPS_PER_FRAME is 8 at 60Hz => 8/60 seconds simulated max in this call.
        let elapsed = ui.runner().unwrap().elapsed_seconds();
        assert!(elapsed > 0.0);
        assert!(elapsed <= (MAX_STEPS_PER_FRAME as f64) * (1.0 / 60.0) + 0.0001);

        let mut bad = PlaytestUiState::new();
        bad.create_demo_scene();
        bad.start();
        bad.tick(f32::NAN);
        assert!(bad.last_error().is_some());
        assert!(!bad.is_playing()); // paused on error
    }

    #[test]
    fn input_changes_selected_velocity_only_in_play_mode() {
        let mut ui = PlaytestUiState::new();
        ui.create_demo_scene();
        // not playing => no change
        let before = ui.scene().to_ogon_string().unwrap();
        let applied = ui.nudge_selected_velocity(1.0, 0.0);
        assert!(!applied);
        assert_eq!(ui.scene().to_ogon_string().unwrap(), before);

        ui.start();
        let applied = ui.nudge_selected_velocity(1.0, 0.0);
        assert!(applied);
        let selected = ui.selected_object_info().unwrap();
        assert!(selected.velocity[0] > 1.5); // Player started at 1.5
        assert_eq!(selected.name, "Player");
    }

    #[test]
    fn save_load_state_roundtrip_and_restore_does_not_mutate_on_error() {
        let dir = temp_dir("state-roundtrip");
        let mut ui = PlaytestUiState::new();
        ui.create_demo_scene();
        ui.start();
        ui.tick(1.0 / 60.0);
        ui.tick(1.0 / 60.0);
        ui.pause();
        let snapshot_text = ui
            .runner()
            .unwrap()
            .snapshot()
            .unwrap()
            .to_ogon_string()
            .unwrap();
        ui.save_state_to_project(&dir);
        let state_path = project_state_path(&dir);
        assert!(state_path.is_file());

        let mut loaded = PlaytestUiState::new();
        loaded.load_state_from_project(&dir);
        let loaded_text = loaded
            .runner()
            .unwrap()
            .snapshot()
            .unwrap()
            .to_ogon_string()
            .unwrap();
        assert_eq!(loaded_text, snapshot_text);
        assert_eq!(loaded.runner().unwrap().step_count(), 2);

        // continue simulation deterministically
        let mut control = PlaytestUiState::new();
        control.create_demo_scene();
        control.start();
        control.tick(1.0 / 60.0);
        control.tick(1.0 / 60.0);
        control.pause();
        // resume both and step
        control.resume();
        control.step_once();
        loaded.resume();
        loaded.step_once();
        assert_eq!(
            control
                .runner()
                .unwrap()
                .snapshot()
                .unwrap()
                .to_ogon_string()
                .unwrap(),
            loaded
                .runner()
                .unwrap()
                .snapshot()
                .unwrap()
                .to_ogon_string()
                .unwrap()
        );

        // broken/JSON/oversized/missing => status, no mutation
        let before = loaded.scene().to_ogon_string().unwrap();
        write_file(&state_path, "{broken");
        loaded.load_state_from_project(&dir);
        assert!(loaded.last_error().is_some());
        assert_eq!(loaded.scene().to_ogon_string().unwrap(), before);

        write_file(&state_path, "OGON not a save");
        loaded.load_state_from_project(&dir);
        assert!(loaded.last_error().is_some());
        assert_eq!(loaded.scene().to_ogon_string().unwrap(), before);

        let missing_dir = temp_dir("missing-state");
        loaded.load_state_from_project(&missing_dir);
        assert!(loaded.last_error().is_some());
        assert_eq!(loaded.scene().to_ogon_string().unwrap(), before);

        // save without session
        let mut no_session = PlaytestUiState::new();
        no_session.save_state_to_project(&dir);
        assert!(no_session.last_error().is_some());

        let _ = fs::remove_dir_all(dir);
        let _ = fs::remove_dir_all(missing_dir);
    }

    #[test]
    fn playtest_input_mapping_is_play_mode_only() {
        use threetone::input::{ButtonState, InputEvent, InputState};
        let mut ui = PlaytestUiState::new();
        ui.create_demo_scene();
        ui.start();
        let mut input = InputState::new();
        let snapshot = input.update(vec![InputEvent::Key {
            code: 68,
            state: ButtonState::Pressed,
        }]);
        let consumed = ui.handle_play_input(&snapshot);
        assert!(consumed);
        let selected = ui.selected_object_info().unwrap();
        assert!(selected.velocity[0] > 1.5);

        // Outside play mode, not consumed.
        ui.pause();
        let mut input2 = InputState::new();
        let snapshot2 = input2.update(vec![InputEvent::Key {
            code: 68,
            state: ButtonState::Pressed,
        }]);
        assert!(!ui.handle_play_input(&snapshot2));
    }
}
