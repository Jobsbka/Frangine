//! DEMO-003: playable isometric RPG «Лунный кристалл».
//!
//! Entry point and native application loop. Gameplay rules live in [`game`],
//! procedural GL rendering/skinning/particles/lights in [`render_scene`],
//! Russian UI in [`ui_system`] and the real-time-safe synthesizer in [`audio`].
//! `THREETONE_ISO_RPG_MAX_FRAMES=<n>` bounds the native loop for smoke tests.

#![warn(clippy::all, clippy::pedantic)]
// Example-only allow list matching `examples/editor/main.rs`: numeric casts
// used by procedural geometry/texture generation and long frame/UI routines.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools
)]

mod audio;
mod game;
mod render_scene;
mod ui_system;

use std::sync::Arc;

use threetone::audio::AudioSpec;
use threetone::game::GameApplication;
use threetone::input::InputSnapshot;
use threetone::native::NativeHost;
use threetone::platform::{platform, Platform};
use threetone::render::Renderer;
use threetone::ui_dialogue::DialogueUiAction;

use audio::{
    IsoAudioProcessor, SharedAudio, EVENT_DIALOGUE_BLIP, EVENT_DIALOGUE_OPEN, EVENT_DOOR_LOCKED,
    EVENT_DOOR_OPEN, EVENT_HERB, EVENT_PICKUP, EVENT_QUEST_COMPLETE, EVENT_QUEST_START, EVENT_STEP,
    EVENT_THANKS, EVENT_UI_CLICK, EVENT_VICTORY,
};
use game::{Game, GameEvent, MoveInput, Phase, SaveError};
use render_scene::RenderScene;
use ui_system::{
    build_ui_input, UiAction, UiMode, UiSystem, MESSAGE_LOADED, MESSAGE_NOTHING_TO_SAVE,
    MESSAGE_SAVED, MESSAGE_SAVE_NOT_FOUND, VIEWPORT_HEIGHT, VIEWPORT_WIDTH,
};

const WINDOW_TITLE: &str = "3Tone: Лунный кристалл — DEMO-003";
const WINDOW_WIDTH: u32 = VIEWPORT_WIDTH;
const WINDOW_HEIGHT: u32 = VIEWPORT_HEIGHT;

const FIXED_STEP: f32 = 1.0 / 60.0;
const MAX_SUBSTEPS: u32 = 8;
const MAX_FRAME_DELTA: f32 = 0.25;
const AUDIO_DEFAULT_VOLUME: f32 = 0.8;

const AUDIO_SPEC: AudioSpec = AudioSpec {
    sample_rate: 48_000,
    channels: 2,
    block_size: 256,
};

const KEY_ESCAPE: i32 = 256;
const KEY_ENTER: i32 = 257;
const KEY_SPACE: i32 = 32;
const KEY_E: i32 = 69;
const KEY_W: i32 = 87;
const KEY_A: i32 = 65;
const KEY_S: i32 = 83;
const KEY_D: i32 = 68;
const KEY_RIGHT: i32 = 262;
const KEY_LEFT: i32 = 263;
const KEY_DOWN: i32 = 264;
const KEY_UP: i32 = 265;

fn sanitize_dt(delta_seconds: f32) -> f32 {
    if delta_seconds.is_finite() && delta_seconds > 0.0 {
        delta_seconds.min(MAX_FRAME_DELTA)
    } else {
        0.0
    }
}

fn movement_from_snapshot(snapshot: &InputSnapshot) -> MoveInput {
    let down = |code: i32| snapshot.keys_down.contains(&code);
    let mut screen_x = 0.0_f32;
    if down(KEY_A) || down(KEY_LEFT) {
        screen_x -= 1.0;
    }
    if down(KEY_D) || down(KEY_RIGHT) {
        screen_x += 1.0;
    }
    let mut screen_y = 0.0_f32;
    if down(KEY_W) || down(KEY_UP) {
        screen_y -= 1.0;
    }
    if down(KEY_S) || down(KEY_DOWN) {
        screen_y += 1.0;
    }
    MoveInput::new(screen_x, screen_y)
}

fn event_audio_bit(event: &GameEvent) -> u32 {
    match event {
        GameEvent::UiClick => EVENT_UI_CLICK,
        GameEvent::DialogueOpen(_) => EVENT_DIALOGUE_OPEN,
        GameEvent::DialogueBlip => EVENT_DIALOGUE_BLIP,
        GameEvent::Pickup(_) => EVENT_PICKUP,
        GameEvent::DoorOpen => EVENT_DOOR_OPEN,
        GameEvent::DoorLocked => EVENT_DOOR_LOCKED,
        GameEvent::QuestStarted => EVENT_QUEST_START,
        GameEvent::QuestCompleted => EVENT_QUEST_COMPLETE,
        GameEvent::HerbReceived => EVENT_HERB,
        GameEvent::Sfx(name) => match name.as_str() {
            "herb" => EVENT_HERB,
            "thanks" => EVENT_THANKS,
            _ => 0,
        },
        GameEvent::Victory => EVENT_VICTORY,
        GameEvent::Step => EVENT_STEP,
    }
}

/// Terminate the demo process for the menu `ВЫХОД` action.
///
/// `NativeHost` exposes no close API, so the menu quit button terminates the
/// process with status 0; the OS reclaims window, GL context and audio device.
fn quit_process() -> ! {
    std::process::exit(0);
}

struct IsoRpgApp {
    game: Game,
    shared_audio: Arc<SharedAudio>,
    render_scene: RenderScene,
    ui_system: UiSystem,
    accumulator: f32,
    frame_dt: f32,
}

impl IsoRpgApp {
    fn new(game: Game) -> Result<Self, String> {
        let shared_audio = SharedAudio::new();
        shared_audio.set_volume(AUDIO_DEFAULT_VOLUME);
        let render_scene = RenderScene::new()?;
        let ui_system = UiSystem::new()?;
        Ok(Self {
            game,
            shared_audio,
            render_scene,
            ui_system,
            accumulator: 0.0,
            frame_dt: 0.0,
        })
    }

    fn apply_ui_action(&mut self, action: UiAction) -> Result<(), String> {
        self.game.notify_ui_click();
        match action {
            UiAction::Play => {
                self.game
                    .restart()
                    .map_err(|error| format!("не удалось начать новую игру: {error}"))?;
                let _ = self.game.start_game();
                self.ui_system.clear_status_message();
                self.accumulator = 0.0;
            }
            UiAction::Save => {
                if self.game.has_saveable_progress() {
                    let path = Game::default_save_path();
                    match self.game.save_to_path(&path) {
                        Ok(()) => self.ui_system.set_status_message(MESSAGE_SAVED),
                        Err(error) => {
                            let message = format!("Ошибка сохранения: {error}");
                            self.ui_system.set_status_message(&message);
                        }
                    }
                } else {
                    self.ui_system.set_status_message(MESSAGE_NOTHING_TO_SAVE);
                }
            }
            UiAction::Load => {
                let path = Game::default_save_path();
                match self.game.restore_from_path(&path) {
                    Ok(()) => {
                        self.game.show_message(MESSAGE_LOADED);
                        self.ui_system.clear_status_message();
                        self.accumulator = 0.0;
                    }
                    Err(SaveError::NotFound(_)) => {
                        self.ui_system.set_status_message(MESSAGE_SAVE_NOT_FOUND);
                    }
                    Err(error) => {
                        let message = format!("Ошибка загрузки: {error}");
                        self.ui_system.set_status_message(&message);
                    }
                }
            }
            UiAction::ToggleControls => self.ui_system.toggle_controls(),
            UiAction::Quit => quit_process(),
            UiAction::Resume => {
                let _ = self.game.resume();
                self.accumulator = 0.0;
            }
            UiAction::Restart | UiAction::PlayAgain => {
                self.game
                    .restart()
                    .map_err(|error| format!("не удалось перезапустить игру: {error}"))?;
                let _ = self.game.start_game();
                self.ui_system.clear_status_message();
                self.accumulator = 0.0;
            }
            UiAction::MainMenu => {
                self.game.go_to_menu();
                self.ui_system.clear_status_message();
                self.accumulator = 0.0;
            }
        }
        Ok(())
    }

    fn handle_dialogue_frame(
        &mut self,
        frame: &threetone::ui_dialogue::DialogueUiFrame,
    ) -> Result<(), String> {
        let map_err = |error: game::GameError| format!("ошибка диалога: {error}");
        if matches!(frame.action, Some(DialogueUiAction::Cancelled)) {
            self.game
                .after_dialogue_frame(&frame.events, false)
                .map_err(map_err)?;
            self.game.finish_dialogue().map_err(map_err)?;
            return Ok(());
        }
        if frame.action.is_some() {
            self.game.blip();
        }
        self.game
            .after_dialogue_frame(&frame.events, frame.finished)
            .map_err(map_err)
    }

    fn submit_audio_events(&mut self) {
        for event in self.game.drain_events() {
            let bit = event_audio_bit(&event);
            if bit != 0 {
                self.shared_audio.trigger(bit);
            }
        }
        let ambient = !matches!(self.game.phase(), Phase::Menu);
        self.shared_audio.set_ambient(ambient);
    }
}

impl GameApplication for IsoRpgApp {
    fn on_init(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn on_update(&mut self, delta_seconds: f32, input: &InputSnapshot) -> Result<(), String> {
        let dt = sanitize_dt(delta_seconds);
        self.frame_dt = dt;
        self.ui_system.tick(dt);
        let ui_input = build_ui_input(input, dt)?;
        self.ui_system.begin_frame(&ui_input)?;

        let mut dialogue_frame = None;
        let action = {
            let Self {
                game, ui_system, ..
            } = self;
            let action = ui_system.layout(game)?;
            if game.phase() == Phase::Dialogue {
                if let Some(session) = game.dialogue_session_mut() {
                    dialogue_frame = Some(ui_system.draw_dialogue(&ui_input, session)?);
                }
            }
            ui_system.finish_frame()?;
            action
        };

        let had_action = action.is_some();
        if let Some(action) = action {
            self.apply_ui_action(action)?;
        }
        let had_dialogue_frame = dialogue_frame.is_some();
        if let Some(frame) = dialogue_frame {
            self.handle_dialogue_frame(&frame)?;
        }

        // Escape pauses/resumes in gameplay; inside a dialogue `DialogueUi`
        // owns Escape and reports a cancellation frame instead, so the same
        // key press must not also pause gameplay on the frame the panel closes.
        if !had_dialogue_frame
            && !matches!(self.game.phase(), Phase::Dialogue)
            && input.keys_pressed.contains(&KEY_ESCAPE)
        {
            match self.game.phase() {
                Phase::Playing => {
                    let _ = self.game.pause();
                    self.accumulator = 0.0;
                }
                Phase::Paused => {
                    let _ = self.game.resume();
                    self.accumulator = 0.0;
                }
                Phase::Menu | Phase::Victory | Phase::Dialogue => {}
            }
        }

        if !had_action
            && !had_dialogue_frame
            && self.game.phase() == Phase::Playing
            && (input.keys_pressed.contains(&KEY_E)
                || input.keys_pressed.contains(&KEY_ENTER)
                || input.keys_pressed.contains(&KEY_SPACE))
        {
            self.game
                .interact()
                .map_err(|error| format!("ошибка взаимодействия: {error}"))?;
        }

        let move_input = movement_from_snapshot(input);
        if self.game.phase() == Phase::Playing {
            self.accumulator += dt;
            let mut substeps = 0_u32;
            while self.accumulator >= FIXED_STEP && substeps < MAX_SUBSTEPS {
                self.game
                    .step(FIXED_STEP, move_input)
                    .map_err(|error| format!("ошибка шага игры: {error}"))?;
                self.accumulator -= FIXED_STEP;
                substeps += 1;
            }
            if substeps == MAX_SUBSTEPS && self.accumulator >= FIXED_STEP {
                self.accumulator = 0.0;
            }
        } else {
            self.accumulator = 0.0;
        }

        self.submit_audio_events();
        Ok(())
    }

    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        self.render_scene
            .update_and_render(renderer, &self.game, self.frame_dt)?;

        match self.ui_system.mode() {
            UiMode::Auto => {
                let (list, atlases) = self.ui_system.draw_data();
                let result = renderer.submit_ui(list, atlases, [VIEWPORT_WIDTH, VIEWPORT_HEIGHT]);
                if let Err(error) = result {
                    eprintln!(
                        "iso_rpg: GL UI недоступен ({error}); используется программный fallback UI"
                    );
                    self.ui_system.enable_software_fallback();
                    let (list, atlases) = self.ui_system.draw_data();
                    self.render_scene
                        .submit_ui_fallback(renderer, list, atlases)?;
                }
            }
            UiMode::SoftwareFallback => {
                let (list, atlases) = self.ui_system.draw_data();
                self.render_scene
                    .submit_ui_fallback(renderer, list, atlases)?;
            }
        }
        Ok(())
    }

    fn on_shutdown(&mut self) -> Result<(), String> {
        self.shared_audio.set_ambient(false);
        Ok(())
    }
}

fn run_demo() -> Result<(), String> {
    let game = Game::new().map_err(|error| format!("не удалось создать игру: {error}"))?;
    let mut app = IsoRpgApp::new(game)?;

    let native = platform();
    let (window, graphics) = native
        .create_render_target(WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT)
        .map_err(|error| format!("не удалось создать окно и GL-контекст: {error}"))?;
    let mut host = NativeHost::new(window, graphics)
        .map_err(|error| format!("не удалось запустить нативный хост: {error}"))?;

    if let Ok(raw) = std::env::var("THREETONE_ISO_RPG_MAX_FRAMES") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let frames: usize = trimmed.parse().map_err(|_| {
                format!("некорректное значение THREETONE_ISO_RPG_MAX_FRAMES: {raw}")
            })?;
            if frames == 0 {
                return Err(
                    "THREETONE_ISO_RPG_MAX_FRAMES должно быть положительным числом".to_owned(),
                );
            }
            host.set_max_frames(frames)
                .map_err(|error| format!("не удалось ограничить число кадров: {error}"))?;
        }
    }

    let processor = IsoAudioProcessor::new(Arc::clone(&app.shared_audio));
    let mut audio = match native.create_audio_output(AUDIO_SPEC, Box::new(processor)) {
        Ok(mut output) => match output.start() {
            Ok(()) => Some(output),
            Err(error) => {
                eprintln!("iso_rpg: звук не запущен ({error}); продолжаем без звука");
                None
            }
        },
        Err(error) => {
            eprintln!("iso_rpg: звук недоступен ({error}); продолжаем без звука");
            None
        }
    };

    let result = host
        .run(&mut app)
        .map_err(|error| format!("ошибка главного цикла: {error}"));

    if let Some(output) = audio.as_mut() {
        match output.stop() {
            Ok(()) => {
                if let Some(error) = output.last_error() {
                    eprintln!("iso_rpg: ошибка звукового устройства: {error}");
                }
            }
            Err(error) => eprintln!("iso_rpg: ошибка остановки звука: {error}"),
        }
    }
    result
}

fn main() {
    if let Err(error) = run_demo() {
        eprintln!("ошибка iso_rpg: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn movement_input_combines_wasd_and_arrows() {
        let mut snapshot = InputSnapshot::default();
        snapshot.keys_down = vec![KEY_W];
        let input = movement_from_snapshot(&snapshot);
        assert_eq!(input, MoveInput::new(0.0, -1.0));
        snapshot.keys_down = vec![KEY_D, KEY_DOWN];
        let input = movement_from_snapshot(&snapshot);
        assert_eq!(input, MoveInput::new(1.0, 1.0));
        snapshot.keys_down = vec![KEY_LEFT, KEY_UP];
        let input = movement_from_snapshot(&snapshot);
        assert_eq!(input, MoveInput::new(-1.0, -1.0));
        snapshot.keys_down.clear();
        assert_eq!(movement_from_snapshot(&snapshot), MoveInput::new(0.0, 0.0));
    }

    #[test]
    fn audio_event_mapping_covers_game_events() {
        assert_eq!(event_audio_bit(&GameEvent::UiClick), EVENT_UI_CLICK);
        assert_eq!(event_audio_bit(&GameEvent::DoorLocked), EVENT_DOOR_LOCKED);
        assert_eq!(event_audio_bit(&GameEvent::Step), EVENT_STEP);
        assert_eq!(event_audio_bit(&GameEvent::Victory), EVENT_VICTORY);
        assert_eq!(event_audio_bit(&GameEvent::QuestStarted), EVENT_QUEST_START);
        assert_eq!(
            event_audio_bit(&GameEvent::Sfx("herb".to_owned())),
            EVENT_HERB
        );
        assert_eq!(
            event_audio_bit(&GameEvent::Sfx("thanks".to_owned())),
            EVENT_THANKS
        );
        assert_eq!(
            event_audio_bit(&GameEvent::Pickup("crystal".to_owned())),
            EVENT_PICKUP
        );
        assert_eq!(event_audio_bit(&GameEvent::Sfx("unknown".to_owned())), 0);
    }

    #[test]
    fn delta_sanitizer_handles_bad_values() {
        assert_eq!(sanitize_dt(f32::NAN), 0.0);
        assert_eq!(sanitize_dt(f32::INFINITY), 0.0);
        assert_eq!(sanitize_dt(-1.0), 0.0);
        assert!((sanitize_dt(10.0) - MAX_FRAME_DELTA).abs() < f32::EPSILON);
        assert!((sanitize_dt(1.0 / 60.0) - 1.0 / 60.0).abs() < f32::EPSILON);
    }
}
