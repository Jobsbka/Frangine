//! Headless game logic and quest state for DEMO-003 «Лунный кристалл».
//!
//! This module owns every gameplay rule without touching a window, GL, audio
//! or the UI. The simulation is fully deterministic: identical inputs (fixed
//! [`step`](Game::step) calls and dialogue actions) produce identical state and
//! events on every run.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

#[cfg(test)]
use threetone::dialogue::DialogueOutcome;
use threetone::dialogue::{
    DialogueError, DialogueEvent, DialogueGraph, DialogueSession, DialogueState,
};
use threetone::ga::Motor;
#[cfg(test)]
use threetone::iso_world::find_path;
use threetone::iso_world::{
    Entity, EntityId, EntityKind, InteractKind, IsoError, IsoWorld, Tile, TileMap,
};
use threetone::json::{self, Value as JsonValue};

/// Height of the village map in tiles.
pub const MAP_HEIGHT: usize = 12;
/// Edge length of one tile in world units (metres).
pub const TILE_SIZE: f32 = 1.0;
/// Hero walking speed in metres per second.
pub const PLAYER_SPEED: f32 = 2.8;
/// World distance between two audible/visible footstep events.
pub const STEP_DISTANCE: f32 = 0.55;
/// How long a toast message stays visible, in seconds.
pub const MESSAGE_DURATION: f32 = 3.2;
/// Save file schema version written by [`Game::to_save_json`].
pub const SAVE_SCHEMA_VERSION: u64 = 1;
/// Environment variable overriding the default save file path.
pub const SAVE_ENV_VAR: &str = "THREETONE_ISO_RPG_SAVE";
/// Default save file name inside the system temporary directory.
pub const SAVE_FILE_NAME: &str = "3tone_iso_rpg_save.json";
const MAX_SAVE_FILE_ENTRIES: usize = 128;
const MAX_SAVE_FLAGS: usize = 256;
const MAX_SAVE_NAME_CHARS: usize = 64;
const MAX_SAVE_INTEGER: f64 = 9_007_199_254_740_992.0;
const MAX_SAFE_SAVE_STEPS: u64 = 9_007_199_254_740_992;

/// Resolve the deterministic save path: `THREETONE_ISO_RPG_SAVE` when set and
/// non-empty, otherwise `<temp_dir>/3tone_iso_rpg_save.json`.
#[must_use]
pub fn default_save_path() -> PathBuf {
    if let Ok(value) = std::env::var(SAVE_ENV_VAR) {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    std::env::temp_dir().join(SAVE_FILE_NAME)
}

/// ASCII map rows (`y = 0` is the first row). The vertical fence at `x = 8`
/// separates the village from the moon garden; the only passage is the door
/// `D` at `(8, 4)`.
pub const MAP_ROWS: [&str; MAP_HEIGHT] = [
    "################",
    "#.......#......#",
    "#.......#......#",
    "#.......#......#",
    "#.......D......#",
    "#.......#......#",
    "#.......#......#",
    "#.......#......#",
    "#.~~....#......#",
    "#.~~....#......#",
    "#.......#......#",
    "################",
];

/// Grid cell of the locked garden gate.
pub const DOOR_TILE: (i32, i32) = (8, 4);
/// Grid cell where the hero starts.
pub const PLAYER_START_TILE: (i32, i32) = (2, 2);
/// Grid cell of the elder.
pub const ELDER_TILE: (i32, i32) = (4, 2);
/// Grid cell of the herbalist.
pub const HERBALIST_TILE: (i32, i32) = (6, 2);
/// Grid cell of the moon crystal pedestal.
pub const CRYSTAL_TILE: (i32, i32) = (12, 8);

/// Player-visible Russian hint when the gate is locked.
pub const MESSAGE_DOOR_LOCKED: &str = "Калитка заперта. Нужен ключ.";
/// Player-visible Russian hint after opening the gate.
pub const MESSAGE_DOOR_OPENED: &str = "Калитка открыта.";
/// Player-visible Russian hint after closing the gate.
pub const MESSAGE_DOOR_CLOSED: &str = "Калитка закрыта.";
/// Player-visible Russian hint when closing is blocked by an entity in the doorway.
pub const MESSAGE_DOOR_BLOCKED: &str = "Калитка не закрывается: проход занят.";
/// Player-visible Russian hint after collecting the crystal.
pub const MESSAGE_CRYSTAL_FOUND: &str = "Вы нашли Лунный кристалл! Вернитесь к старейшине.";
/// Player-visible Russian hint after accepting the quest.
pub const MESSAGE_QUEST_STARTED: &str = "Задание начато: найдите Лунный кристалл за калиткой.";
/// Player-visible Russian message when the herbalist shares herbs.
pub const MESSAGE_HERB_RECEIVED: &str = "Травница Мила дала вам лунные травы.";

/// Quest objective text for each stage (`0..=3`).
pub const QUEST_STAGE_TEXTS: [&str; 4] = [
    "Поговорите со старейшиной в деревне",
    "Найдите Лунный кристалл за калиткой",
    "Вернитесь к старейшине",
    "Задание выполнено",
];

/// Elder dialogue graph in strict schema 1 JSON.
pub const DIALOGUE_ELDER_JSON: &str = r#"{
    "version": 1,
    "start": "start",
    "title": "Старейшина Илья",
    "nodes": [
        {
            "id": "start",
            "speaker": "Старейшина Илья",
            "portrait": "elder",
            "lines": [
                "Здравствуй, странник! Ночная роща ждёт света Лунного кристалла.",
                "Что тебя привело в нашу деревню?"
            ],
            "choices": [
                {
                    "text": "Чем я могу помочь?",
                    "next": "accept",
                    "condition": {
                        "type": "not",
                        "condition": { "type": "flag", "name": "quest_started" }
                    },
                    "effects": [
                        { "type": "set_flag", "name": "quest_started", "value": true },
                        { "type": "give_item", "name": "key", "count": 1 },
                        { "type": "emit_event", "name": "quest.started" }
                    ]
                },
                {
                    "text": "Где искать кристалл?",
                    "next": "hint",
                    "condition": {
                        "type": "not",
                        "condition": { "type": "flag", "name": "quest_started" }
                    }
                },
                {
                    "text": "Я уже иду за кристаллом.",
                    "next": "reminder",
                    "condition": {
                        "type": "all",
                        "conditions": [
                            { "type": "flag", "name": "quest_started" },
                            { "type": "not", "condition": { "type": "has_item", "name": "crystal", "count": 1 } },
                            { "type": "not", "condition": { "type": "flag", "name": "quest_complete" } }
                        ]
                    }
                },
                {
                    "text": "Вот Лунный кристалл.",
                    "next": "thanks",
                    "condition": { "type": "has_item", "name": "crystal", "count": 1 },
                    "effects": [
                        { "type": "take_item", "name": "crystal", "count": 1 },
                        { "type": "set_flag", "name": "quest_complete", "value": true },
                        { "type": "add_var", "name": "gold", "delta": 10 },
                        { "type": "emit_event", "name": "quest.completed" }
                    ]
                },
                {
                    "text": "Спасибо за помощь.",
                    "next": "after",
                    "condition": { "type": "flag", "name": "quest_complete" }
                },
                {
                    "text": "Пока, старейшина.",
                    "next": null
                }
            ]
        },
        {
            "id": "accept",
            "speaker": "Старейшина Илья",
            "portrait": "elder",
            "lines": [
                "Возьми ключ от старой калитки на восточной стороне двора.",
                "За калиткой, в лунном саду, на пьедестале стоит Лунный кристалл. Верни его деревне!"
            ],
            "next": null
        },
        {
            "id": "hint",
            "speaker": "Старейшина Илья",
            "portrait": "elder",
            "lines": [
                "Калитка в сад заперта на старый замок.",
                "Кристалл лежит на пьедестале среди деревьев, в дальнем углу сада."
            ],
            "choices": [
                {
                    "text": "Я помогу вернуть кристалл.",
                    "next": "accept",
                    "effects": [
                        { "type": "set_flag", "name": "quest_started", "value": true },
                        { "type": "give_item", "name": "key", "count": 1 },
                        { "type": "emit_event", "name": "quest.started" }
                    ]
                },
                {
                    "text": "Мне нужно подготовиться.",
                    "next": null
                }
            ]
        },
        {
            "id": "reminder",
            "speaker": "Старейшина Илья",
            "portrait": "elder",
            "lines": [
                "Ключ уже у тебя. Открой калитку на восточной стороне двора и забери кристалл в саду."
            ],
            "choices": [
                {
                    "text": "Понял, продолжу путь.",
                    "next": null
                }
            ]
        },
        {
            "id": "after",
            "speaker": "Старейшина Илья",
            "portrait": "elder",
            "lines": [
                "Роща снова освещена благодаря тебе. Отдохни, странник."
            ],
            "choices": [
                {
                    "text": "До свидания.",
                    "next": null
                }
            ]
        },
        {
            "id": "thanks",
            "speaker": "Старейшина Илья",
            "portrait": "elder",
            "lines": [
                "О, ты принёс Лунный кристалл! Роща снова наполнится светом.",
                "Спасибо тебе, странник. Пусть Луна освещает твой путь!"
            ],
            "on_enter": [
                { "type": "emit_event", "name": "sfx.thanks" }
            ],
            "next": null
        }
    ]
}"#;

/// Herbalist dialogue graph in strict schema 1 JSON.
pub const DIALOGUE_HERBALIST_JSON: &str = r#"{
    "version": 1,
    "start": "start",
    "title": "Травница Мила",
    "nodes": [
        {
            "id": "start",
            "speaker": "Травница Мила",
            "portrait": "herbalist",
            "lines": [
                "Ночные травы особенно сильны при свете луны. Будь осторожен в саду!"
            ],
            "choices": [
                {
                    "text": "Расскажи, где искать Лунный кристалл.",
                    "next": "crystal_hint",
                    "condition": {
                        "type": "any",
                        "conditions": [
                            { "type": "flag", "name": "quest_started" },
                            { "type": "has_item", "name": "crystal", "count": 1 }
                        ]
                    }
                },
                {
                    "text": "Дашь целебных трав в дорогу?",
                    "next": "herb",
                    "condition": {
                        "type": "not",
                        "condition": { "type": "flag", "name": "herb_taken" }
                    },
                    "effects": [
                        { "type": "set_flag", "name": "herb_taken", "value": true },
                        { "type": "give_item", "name": "herb", "count": 1 },
                        { "type": "emit_event", "name": "sfx.herb" }
                    ]
                },
                {
                    "text": "Пока, Мила.",
                    "next": null
                }
            ]
        },
        {
            "id": "crystal_hint",
            "speaker": "Травница Мила",
            "portrait": "herbalist",
            "lines": [
                "Калитка в сад заперта. Ключ хранит старейшина Илья.",
                "В саду держись тропинки: кристалл светится на пьедестале у дальних деревьев."
            ],
            "next": null
        },
        {
            "id": "herb",
            "speaker": "Травница Мила",
            "portrait": "herbalist",
            "lines": [
                "Возьми эти лунные травы. Они придадут сил в ночной роще."
            ],
            "choices": [
                {
                    "text": "Спасибо, Мила.",
                    "next": null
                }
            ]
        }
    ]
}"#;

/// High-level phase of the demo.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase {
    /// Title screen is shown.
    Menu,
    /// Free exploration is active.
    Playing,
    /// Pause overlay is shown; simulation is frozen.
    Paused,
    /// A dialogue panel is open and owns input.
    Dialogue,
    /// The quest is complete and the victory screen is shown.
    Victory,
}

/// Typed gameplay errors with Russian user-facing messages.
#[derive(Clone, Debug)]
pub enum GameError {
    /// An underlying `iso_world` operation failed.
    Iso(IsoError),
    /// A dialogue graph or session operation failed.
    Dialogue(DialogueError),
    /// The requested dialogue id has no embedded graph.
    UnknownDialogue(String),
    /// `step` received a non-finite or negative delta time.
    InvalidDelta(f32),
    /// An action was requested in a phase that does not allow it.
    InvalidPhase {
        /// Human-readable action name.
        action: &'static str,
        /// Current game phase.
        phase: Phase,
    },
    /// A second dialogue was requested while one is already open.
    DialogueAlreadyActive,
    /// A dialogue action was requested while no dialogue is open.
    #[cfg(test)]
    NoActiveDialogue,
    /// Dialogue state could not be represented by the game inventory.
    InvalidDialogueState(String),
}

impl fmt::Display for GameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Iso(error) => write!(f, "ошибка игрового мира: {error}"),
            Self::Dialogue(error) => write!(f, "ошибка диалога: {error}"),
            Self::UnknownDialogue(id) => write!(f, "неизвестный диалог: {id}"),
            Self::InvalidDelta(dt) => write!(f, "недопустимый шаг времени: {dt}"),
            Self::InvalidPhase { action, phase } => {
                write!(f, "действие «{action}» недоступно в фазе {phase:?}")
            }
            Self::DialogueAlreadyActive => f.write_str("диалог уже открыт"),
            #[cfg(test)]
            Self::NoActiveDialogue => f.write_str("активный диалог отсутствует"),
            Self::InvalidDialogueState(reason) => {
                write!(f, "некорректное состояние диалога: {reason}")
            }
        }
    }
}

impl std::error::Error for GameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Iso(error) => Some(error),
            Self::Dialogue(error) => Some(error),
            _ => None,
        }
    }
}

impl From<IsoError> for GameError {
    fn from(error: IsoError) -> Self {
        Self::Iso(error)
    }
}

impl From<DialogueError> for GameError {
    fn from(error: DialogueError) -> Self {
        Self::Dialogue(error)
    }
}

/// Typed save/load errors with Russian user-facing messages.
#[derive(Clone, Debug)]
pub enum SaveError {
    /// The save file does not exist.
    NotFound(String),
    /// Reading or writing the save file failed.
    Io(String),
    /// The file is not valid strict JSON.
    Json(String),
    /// The save file has a different schema version.
    UnsupportedVersion(u64),
    /// A JSON object contains a field not defined by the save schema.
    UnknownField {
        /// Object context.
        context: String,
        /// Unexpected field name.
        field: String,
    },
    /// A required field is absent.
    MissingField {
        /// Object context.
        context: String,
        /// Missing field name.
        field: String,
    },
    /// A field has the wrong JSON type.
    InvalidType {
        /// Field path.
        field: String,
        /// Expected type description.
        expected: &'static str,
    },
    /// A field value is outside its allowed range or malformed.
    InvalidValue {
        /// Field path.
        field: String,
        /// Russian reason.
        reason: String,
    },
    /// A saved entity state is not valid for the game.
    InvalidEntity {
        /// Entity label.
        entity: String,
        /// Russian reason.
        reason: String,
    },
    /// A saved entity position is out of bounds, blocked, or invalid.
    InvalidPosition {
        /// Entity label.
        entity: String,
        /// Russian reason.
        reason: String,
    },
    /// Saved fields contradict each other or the game invariants.
    InvalidState(String),
    /// A collection exceeds its schema limit.
    LimitExceeded {
        /// Collection context.
        context: String,
        /// Actual number of entries.
        count: usize,
        /// Allowed maximum.
        limit: usize,
    },
}

impl fmt::Display for SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(path) => write!(f, "сохранение не найдено: {path}"),
            Self::Io(reason) => write!(f, "ошибка файла сохранения: {reason}"),
            Self::Json(reason) => write!(f, "некорректный JSON сохранения: {reason}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "неподдерживаемая версия сохранения: {version}")
            }
            Self::UnknownField { context, field } => {
                write!(f, "неизвестное поле «{field}» в {context}")
            }
            Self::MissingField { context, field } => {
                write!(f, "отсутствует поле «{field}» в {context}")
            }
            Self::InvalidType { field, expected } => {
                write!(f, "поле «{field}» должно иметь тип: {expected}")
            }
            Self::InvalidValue { field, reason } => {
                write!(f, "некорректное значение поля «{field}»: {reason}")
            }
            Self::InvalidEntity { entity, reason } => {
                write!(f, "некорректная сущность «{entity}»: {reason}")
            }
            Self::InvalidPosition { entity, reason } => {
                write!(f, "некорректная позиция сущности «{entity}»: {reason}")
            }
            Self::InvalidState(reason) => {
                write!(f, "некорректное состояние сохранения: {reason}")
            }
            Self::LimitExceeded {
                context,
                count,
                limit,
            } => write!(f, "превышен лимит {context}: {count} > {limit}"),
        }
    }
}

impl std::error::Error for SaveError {}

/// Game event consumed by audio, particles and HUD toasts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GameEvent {
    /// A UI button was clicked.
    UiClick,
    /// A dialogue opened; carries the dialogue id.
    DialogueOpen(String),
    /// A dialogue page was advanced or a choice selected.
    DialogueBlip,
    /// An item was picked up; carries the item id.
    Pickup(String),
    /// The gate changed state.
    DoorOpen,
    /// The gate refused to open because the key is missing.
    DoorLocked,
    /// The elder quest started.
    QuestStarted,
    /// The crystal was handed to the elder.
    QuestCompleted,
    /// The optional herbalist item was received.
    HerbReceived,
    /// A scripted sound effect emitted by a dialogue graph (`sfx.*`).
    Sfx(String),
    /// The victory screen was reached.
    Victory,
    /// One footstep travelled [`STEP_DISTANCE`].
    Step,
}

/// Screen-space movement axes in `[-1, 1]`: `screen_x` is right, `screen_y` is down.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MoveInput {
    /// Horizontal screen axis (right positive).
    pub screen_x: f32,
    /// Vertical screen axis (down positive).
    pub screen_y: f32,
}

impl MoveInput {
    /// Construct a new movement input.
    #[must_use]
    pub const fn new(screen_x: f32, screen_y: f32) -> Self {
        Self { screen_x, screen_y }
    }
}

/// Convert screen-space movement axes into a normalized world-space XZ direction.
///
/// With the isometric camera looking from `+X +Y +Z`, screen right is
/// `(+X, -Z)` and screen down is `(+X, +Z)`:
///
/// ```text
/// world_x = screen_x + screen_y
/// world_z = -screen_x + screen_y
/// ```
///
/// Non-finite axes are clamped to zero and the result is normalized so diagonal
/// input never moves faster than cardinal input.
#[must_use]
pub fn screen_to_world(input: MoveInput) -> [f32; 2] {
    let sx = if input.screen_x.is_finite() {
        input.screen_x.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let sy = if input.screen_y.is_finite() {
        input.screen_y.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let wx = sx + sy;
    let wz = sy - sx;
    let length = wx.hypot(wz);
    if length <= 1.0e-6 || !length.is_finite() {
        [0.0, 0.0]
    } else {
        [wx / length, wz / length]
    }
}

/// Return the embedded schema-1 JSON graph for `id`.
pub fn dialogue_json(id: &str) -> Result<&'static str, GameError> {
    match id {
        "elder" => Ok(DIALOGUE_ELDER_JSON),
        "herbalist" => Ok(DIALOGUE_HERBALIST_JSON),
        other => Err(GameError::UnknownDialogue(other.to_owned())),
    }
}

/// Complete deterministic game state.
#[derive(Clone, Debug)]
pub struct Game {
    phase: Phase,
    world: IsoWorld,
    player_id: EntityId,
    elder_id: EntityId,
    herbalist_id: EntityId,
    door_id: EntityId,
    crystal_id: EntityId,
    inventory: BTreeMap<String, u32>,
    flags: BTreeMap<String, bool>,
    quest_stage: u32,
    steps_count: u64,
    elapsed_time: f32,
    walk_distance: f32,
    player_moving: bool,
    event_queue: Vec<GameEvent>,
    message: String,
    message_time_left: f32,
    dialogue_session: Option<DialogueSession>,
    dialogue_graph_id: String,
    quest_started_announced: bool,
    quest_completed_announced: bool,
    victory_announced: bool,
    started: bool,
}

impl Game {
    /// Build a fresh game in [`Phase::Menu`] with the full initial world.
    pub fn new() -> Result<Self, GameError> {
        let tile_map = TileMap::from_rows(&MAP_ROWS, TILE_SIZE)?;
        let world = build_world(tile_map)?;
        let player_id = world
            .entities()
            .iter()
            .find(|entity| entity.kind == EntityKind::Player)
            .map(|entity| entity.id)
            .ok_or(GameError::InvalidDialogueState(
                "в мире отсутствует герой".to_owned(),
            ))?;
        let elder_id = find_entity_id(&world, "elder")?;
        let herbalist_id = find_entity_id(&world, "herbalist")?;
        let door_id = find_entity_by_kind(&world, "дверь", |kind| {
            matches!(kind, EntityKind::Door)
        })?;
        let crystal_id = find_entity_by_kind(
            &world,
            "кристалл",
            |kind| matches!(kind, EntityKind::Item { item } if item == "crystal"),
        )?;

        let mut inventory = BTreeMap::new();
        inventory.insert("gold".to_owned(), 0);

        Ok(Self {
            phase: Phase::Menu,
            world,
            player_id,
            elder_id,
            herbalist_id,
            door_id,
            crystal_id,
            inventory,
            flags: BTreeMap::new(),
            quest_stage: 0,
            steps_count: 0,
            elapsed_time: 0.0,
            walk_distance: 0.0,
            player_moving: false,
            event_queue: Vec::new(),
            message: String::new(),
            message_time_left: 0.0,
            dialogue_session: None,
            dialogue_graph_id: String::new(),
            quest_started_announced: false,
            quest_completed_announced: false,
            victory_announced: false,
            started: false,
        })
    }

    /// Reset everything to a brand-new [`Phase::Menu`] state.
    pub fn restart(&mut self) -> Result<(), GameError> {
        *self = Self::new()?;
        Ok(())
    }

    /// Return to the main menu while preserving the current world and quest
    /// progress (so the menu can save it and the cat preview stays in context).
    pub fn go_to_menu(&mut self) {
        if self.phase == Phase::Dialogue {
            self.dialogue_session = None;
            self.dialogue_graph_id.clear();
        }
        self.phase = Phase::Menu;
        self.player_moving = false;
    }

    /// Leave the menu and start exploring. Returns `true` on a transition.
    pub fn start_game(&mut self) -> bool {
        if self.phase == Phase::Menu {
            self.phase = Phase::Playing;
            self.player_moving = false;
            self.started = true;
            true
        } else {
            false
        }
    }

    /// Whether there is a started session to save (a fresh title menu has
    /// nothing to save and reports «Нечего сохранять»).
    #[must_use]
    pub fn has_saveable_progress(&self) -> bool {
        self.started
            || self.phase != Phase::Menu
            || self.quest_stage > 0
            || self.steps_count > 0
            || self.elapsed_time > 0.0
            || self.inventory_count("key") > 0
            || self.inventory_count("crystal") > 0
            || self.inventory_count("herb") > 0
    }

    /// Show a toast/status message in the HUD.
    pub fn show_message(&mut self, text: &str) {
        self.set_message(text);
    }

    /// Resolve the save path (`THREETONE_ISO_RPG_SAVE` or temp file).
    #[must_use]
    pub fn default_save_path() -> PathBuf {
        default_save_path()
    }

    /// Pause free exploration. Returns `true` on a transition.
    pub fn pause(&mut self) -> bool {
        if self.phase == Phase::Playing {
            self.phase = Phase::Paused;
            self.player_moving = false;
            true
        } else {
            false
        }
    }

    /// Resume from pause. Returns `true` on a transition.
    pub fn resume(&mut self) -> bool {
        if self.phase == Phase::Paused {
            self.phase = Phase::Playing;
            true
        } else {
            false
        }
    }

    /// Current phase.
    #[must_use]
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Read-only access to the world (used by tests and renderers).
    #[must_use]
    pub fn world(&self) -> &IsoWorld {
        &self.world
    }

    /// Read-write access to the world (for tests and tools).
    #[cfg(test)]
    pub fn world_mut(&mut self) -> &mut IsoWorld {
        &mut self.world
    }

    /// Hero entity id.
    #[must_use]
    pub fn player_id(&self) -> EntityId {
        self.player_id
    }

    /// Elder entity id.
    #[must_use]
    pub fn elder_id(&self) -> EntityId {
        self.elder_id
    }

    /// Herbalist entity id.
    #[must_use]
    pub fn herbalist_id(&self) -> EntityId {
        self.herbalist_id
    }

    /// Gate entity id.
    #[must_use]
    pub fn door_id(&self) -> EntityId {
        self.door_id
    }

    /// Crystal entity id.
    #[must_use]
    pub fn crystal_id(&self) -> EntityId {
        self.crystal_id
    }

    /// Current quest stage (`0..=3`).
    #[must_use]
    pub fn quest_stage(&self) -> u32 {
        self.quest_stage
    }

    /// Total completed footsteps.
    #[must_use]
    pub fn steps_count(&self) -> u64 {
        self.steps_count
    }

    /// Elapsed simulation time in seconds.
    #[must_use]
    pub fn elapsed_time(&self) -> f32 {
        self.elapsed_time
    }

    /// Whether the hero moved during the last simulation step.
    #[must_use]
    pub fn is_player_moving(&self) -> bool {
        self.player_moving
    }

    /// Number of items of `name` in the bag (including `gold`).
    #[must_use]
    pub fn inventory_count(&self, name: &str) -> u32 {
        self.inventory.get(name).copied().unwrap_or(0)
    }

    /// Value of a gameplay flag (`false` when absent).
    #[must_use]
    pub fn flag(&self, name: &str) -> bool {
        self.flags.get(name).copied().unwrap_or(false)
    }

    /// Current toast/status message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Remaining toast duration in seconds.
    #[must_use]
    pub fn message_time_left(&self) -> f32 {
        self.message_time_left
    }

    /// Current interaction prompt, or an empty string when nothing is in reach.
    #[must_use]
    pub fn interaction_hint(&self) -> String {
        match self.world.find_interaction(self.player_id) {
            Ok(Some(target)) => match target.kind {
                InteractKind::Dialogue { .. } => format!("[E] Поговорить: {}", target.name),
                InteractKind::Door { tile } => {
                    if self.inventory_count("key") == 0 {
                        MESSAGE_DOOR_LOCKED.to_owned()
                    } else {
                        match self.world.map().get(tile.0, tile.1) {
                            Some(Tile::Door { open: true }) => "[E] Закрыть калитку".to_owned(),
                            _ => "[E] Открыть калитку".to_owned(),
                        }
                    }
                }
                InteractKind::Item { item } => {
                    if item == "crystal" {
                        "[E] Взять: Лунный кристалл".to_owned()
                    } else {
                        format!("[E] Взять: {}", target.name)
                    }
                }
            },
            Ok(None) | Err(_) => String::new(),
        }
    }

    /// Current quest objective line.
    #[must_use]
    pub fn quest_objective(&self) -> &'static str {
        QUEST_STAGE_TEXTS
            .get(self.quest_stage as usize)
            .copied()
            .unwrap_or(QUEST_STAGE_TEXTS[0])
    }

    /// Russian quest text for the HUD panel.
    #[must_use]
    pub fn quest_text(&self) -> String {
        self.quest_objective().to_owned()
    }

    /// Russian bag summary for the HUD panel.
    #[must_use]
    pub fn bag_text(&self) -> String {
        let mut parts = Vec::new();
        if self.inventory_count("key") > 0 {
            parts.push("Ключ от калитки".to_owned());
        }
        if self.inventory_count("crystal") > 0 {
            parts.push("Лунный кристалл".to_owned());
        }
        let herbs = self.inventory_count("herb");
        if herbs > 0 {
            parts.push(format!("Лунные травы ×{herbs}"));
        }
        let gold = self.inventory_count("gold");
        if gold > 0 {
            parts.push(format!("Золото: {gold}"));
        }
        if parts.is_empty() {
            "Сумка пуста".to_owned()
        } else {
            format!("Сумка: {}", parts.join(", "))
        }
    }

    /// Hero world position.
    #[must_use]
    pub fn player_position(&self) -> [f32; 3] {
        self.world
            .entity(self.player_id)
            .map_or([0.0, 0.0, 0.0], |entity| entity.position)
    }

    /// Whether the garden gate tile is currently open.
    #[must_use]
    pub fn is_door_open(&self) -> bool {
        matches!(
            self.world.map().get(DOOR_TILE.0, DOOR_TILE.1),
            Some(Tile::Door { open: true })
        )
    }

    /// Whether the crystal pickup is still active in the world.
    #[must_use]
    pub fn is_crystal_available(&self) -> bool {
        self.world
            .entity(self.crystal_id)
            .is_some_and(|entity| entity.active)
    }

    /// Id of the open dialogue graph, or `None`.
    #[cfg(test)]
    #[must_use]
    pub fn dialogue_id(&self) -> Option<&str> {
        if self.dialogue_session.is_some() {
            Some(self.dialogue_graph_id.as_str())
        } else {
            None
        }
    }

    /// Read-only active dialogue session.
    #[cfg(test)]
    #[must_use]
    pub fn dialogue_session(&self) -> Option<&DialogueSession> {
        self.dialogue_session.as_ref()
    }

    /// Mutable active dialogue session for [`threetone::ui_dialogue::DialogueUi`].
    pub fn dialogue_session_mut(&mut self) -> Option<&mut DialogueSession> {
        self.dialogue_session.as_mut()
    }

    /// Drain all queued events in emission order.
    pub fn drain_events(&mut self) -> Vec<GameEvent> {
        std::mem::take(&mut self.event_queue)
    }

    /// Emit one UI click; a second consecutive click before draining is ignored.
    pub fn notify_ui_click(&mut self) {
        if self.event_queue.last() != Some(&GameEvent::UiClick) {
            self.event_queue.push(GameEvent::UiClick);
        }
    }

    /// Set the toast message with the default display duration.
    fn set_message(&mut self, text: &str) {
        self.message.clear();
        self.message.push_str(text);
        self.message_time_left = MESSAGE_DURATION;
    }

    /// Advance the deterministic simulation by `dt` seconds.
    ///
    /// Only [`Phase::Playing`] mutates the world; all other phases validate
    /// `dt` and return without changes.
    pub fn step(&mut self, dt: f32, input: MoveInput) -> Result<(), GameError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(GameError::InvalidDelta(dt));
        }
        if self.phase != Phase::Playing {
            self.player_moving = false;
            return Ok(());
        }
        if dt == 0.0 {
            self.player_moving = false;
            return Ok(());
        }
        self.elapsed_time += dt;
        if self.message_time_left > 0.0 {
            self.message_time_left = (self.message_time_left - dt).max(0.0);
            if self.message_time_left == 0.0 {
                self.message.clear();
            }
        }

        let [wx, wz] = screen_to_world(input);
        if wx == 0.0 && wz == 0.0 {
            self.player_moving = false;
            return Ok(());
        }
        let velocity = [wx * PLAYER_SPEED, 0.0, wz * PLAYER_SPEED];
        let before = self.player_position();
        let result = self.world.move_entity(self.player_id, velocity, dt)?;
        let dx = result.position[0] - before[0];
        let dz = result.position[2] - before[2];
        let distance = dx.hypot(dz);
        self.player_moving = result.moved && distance > 0.0;
        if self.player_moving {
            self.walk_distance += distance;
            let mut guard = 0_u32;
            while self.walk_distance + 1.0e-5 >= STEP_DISTANCE && guard < 64 {
                self.walk_distance = (self.walk_distance - STEP_DISTANCE).max(0.0);
                self.steps_count = self.steps_count.saturating_add(1);
                self.event_queue.push(GameEvent::Step);
                guard += 1;
            }
        }
        Ok(())
    }

    /// Use the nearest interactable entity (`E` / `Enter` / `Space`).
    pub fn interact(&mut self) -> Result<(), GameError> {
        if self.phase != Phase::Playing {
            return Ok(());
        }
        let Some(target) = self.world.find_interaction(self.player_id)? else {
            return Ok(());
        };
        match target.kind {
            InteractKind::Dialogue { dialogue } => {
                if dialogue.is_some() {
                    let _ = self.start_dialogue_for_nearby()?;
                }
                Ok(())
            }
            InteractKind::Door { .. } => {
                if self.inventory_count("key") == 0 {
                    self.event_queue.push(GameEvent::DoorLocked);
                    self.set_message(MESSAGE_DOOR_LOCKED);
                    return Ok(());
                }
                let outcome = match self.world.interact(self.player_id) {
                    Ok(outcome) => outcome,
                    Err(IsoError::DoorBlocked(_)) => {
                        self.set_message(MESSAGE_DOOR_BLOCKED);
                        return Ok(());
                    }
                    Err(error) => return Err(error.into()),
                };
                if let Some(threetone::iso_world::InteractionOutcome::Door { open, .. }) = outcome {
                    self.event_queue.push(GameEvent::DoorOpen);
                    self.set_message(if open {
                        MESSAGE_DOOR_OPENED
                    } else {
                        MESSAGE_DOOR_CLOSED
                    });
                }
                Ok(())
            }
            InteractKind::Item { .. } => {
                let outcome = self.world.interact(self.player_id)?;
                if let Some(threetone::iso_world::InteractionOutcome::Item { item, .. }) = outcome {
                    let count = self.inventory.entry(item.clone()).or_insert(0);
                    *count = count.saturating_add(1);
                    self.event_queue.push(GameEvent::Pickup(item.clone()));
                    if item == "crystal" {
                        self.quest_stage = self.quest_stage.max(2);
                        self.set_message(MESSAGE_CRYSTAL_FOUND);
                    } else {
                        self.set_message("Предмет добавлен в сумку.");
                    }
                }
                Ok(())
            }
        }
    }

    /// Start the dialogue of the NPC currently in reach. Returns `true` when a
    /// dialogue was opened.
    pub fn start_dialogue_for_nearby(&mut self) -> Result<bool, GameError> {
        if self.phase != Phase::Playing {
            return Ok(false);
        }
        let Some(target) = self.world.find_interaction(self.player_id)? else {
            return Ok(false);
        };
        match target.kind {
            InteractKind::Dialogue { dialogue: Some(id) } => {
                self.start_dialogue(&id)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Open a dialogue graph by id, seeding its [`DialogueState`] from the game.
    pub fn start_dialogue(&mut self, dialogue_id: &str) -> Result<(), GameError> {
        if self.dialogue_session.is_some() {
            return Err(GameError::DialogueAlreadyActive);
        }
        if self.phase != Phase::Playing {
            return Err(GameError::InvalidPhase {
                action: "открыть диалог",
                phase: self.phase,
            });
        }
        let json = dialogue_json(dialogue_id)?;
        let graph = DialogueGraph::from_json(json)?;
        let state = self.build_dialogue_state()?;
        let (session, events) = DialogueSession::new(graph, state)?;
        self.dialogue_graph_id.clear();
        self.dialogue_graph_id.push_str(dialogue_id);
        self.dialogue_session = Some(session);
        self.phase = Phase::Dialogue;
        self.player_moving = false;
        self.event_queue
            .push(GameEvent::DialogueOpen(dialogue_id.to_owned()));
        self.process_dialogue_events(&events);
        self.sync_dialogue_state()?;
        Ok(())
    }

    /// Seed a `DialogueState` from the current inventory, flags and variables.
    fn build_dialogue_state(&self) -> Result<DialogueState, GameError> {
        let mut state = DialogueState::new();
        let gold = i64::from(self.inventory_count("gold"));
        state.set_var("gold", gold)?;
        for (name, &count) in &self.inventory {
            if name == "gold" || count == 0 {
                continue;
            }
            state.give_item(name, count)?;
        }
        for (name, &value) in &self.flags {
            state.set_flag(name, value)?;
        }
        Ok(state)
    }

    /// Copy the active dialogue state back into the game inventory and flags.
    pub fn sync_dialogue_state(&mut self) -> Result<(), GameError> {
        let Some(session) = &self.dialogue_session else {
            return Ok(());
        };
        let flags = session.state().flags().clone();
        let items = session.state().items().clone();
        let gold = session.state().var("gold");
        let gold = u32::try_from(gold).map_err(|_| {
            GameError::InvalidDialogueState(format!(
                "запас золота не может быть отрицательным или переполненным: {gold}"
            ))
        })?;

        self.flags = flags;
        self.inventory.clear();
        self.inventory.insert("gold".to_owned(), gold);
        for (name, count) in items {
            if count > 0 {
                self.inventory.insert(name, count);
            }
        }
        self.update_stage_from_state();
        Ok(())
    }

    fn update_stage_from_state(&mut self) {
        if self.flag("quest_complete") {
            self.quest_stage = 3;
        } else if self.inventory_count("crystal") > 0 {
            self.quest_stage = self.quest_stage.max(2);
        } else if self.flag("quest_started") {
            self.quest_stage = self.quest_stage.max(1);
        }
    }

    /// Translate `DialogueEvent`s (`quest.*`, `sfx.*`) into game events.
    pub fn process_dialogue_events(&mut self, events: &[DialogueEvent]) {
        for event in events {
            match event.name.as_str() {
                "quest.started" => {
                    self.flags.insert("quest_started".to_owned(), true);
                    if self.quest_stage == 0 {
                        self.quest_stage = 1;
                    }
                    if !self.quest_started_announced {
                        self.quest_started_announced = true;
                        self.event_queue.push(GameEvent::QuestStarted);
                        self.set_message(MESSAGE_QUEST_STARTED);
                    }
                }
                "quest.completed" => {
                    self.flags.insert("quest_complete".to_owned(), true);
                    self.quest_stage = 3;
                    if !self.quest_completed_announced {
                        self.quest_completed_announced = true;
                        self.event_queue.push(GameEvent::QuestCompleted);
                    }
                }
                name if name.starts_with("sfx.") => {
                    let sfx = name.trim_start_matches("sfx.");
                    if sfx == "herb" {
                        self.event_queue.push(GameEvent::Sfx("herb".to_owned()));
                        self.event_queue.push(GameEvent::HerbReceived);
                        self.set_message(MESSAGE_HERB_RECEIVED);
                    } else {
                        self.event_queue.push(GameEvent::Sfx(sfx.to_owned()));
                    }
                }
                _ => {}
            }
        }
    }

    /// Emit a dialogue blip event (page turn, choice focus/selection).
    pub fn blip(&mut self) {
        self.event_queue.push(GameEvent::DialogueBlip);
    }

    /// Advance the active dialogue by one page, syncing state and events.
    #[cfg(test)]
    pub fn advance_dialogue_page(&mut self) -> Result<(), GameError> {
        let step = {
            let session = self
                .dialogue_session
                .as_mut()
                .ok_or(GameError::NoActiveDialogue)?;
            session.advance_page()?
        };
        self.sync_dialogue_state()?;
        self.process_dialogue_events(&step.events);
        self.event_queue.push(GameEvent::DialogueBlip);
        if matches!(step.outcome, DialogueOutcome::Ended { .. }) {
            self.close_dialogue()?;
        }
        Ok(())
    }

    /// Select a choice on the last page of the active dialogue.
    #[cfg(test)]
    pub fn select_dialogue_choice(&mut self, index: usize) -> Result<(), GameError> {
        let step = {
            let session = self
                .dialogue_session
                .as_mut()
                .ok_or(GameError::NoActiveDialogue)?;
            session.select_choice(index)?
        };
        self.sync_dialogue_state()?;
        self.process_dialogue_events(&step.events);
        self.event_queue.push(GameEvent::DialogueBlip);
        if matches!(step.outcome, DialogueOutcome::Ended { .. }) {
            self.close_dialogue()?;
        }
        Ok(())
    }

    /// Apply one [`threetone::ui_dialogue::DialogueUiFrame`] to the game.
    pub fn after_dialogue_frame(
        &mut self,
        events: &[DialogueEvent],
        finished: bool,
    ) -> Result<(), GameError> {
        if self.phase != Phase::Dialogue {
            return Ok(());
        }
        self.sync_dialogue_state()?;
        self.process_dialogue_events(events);
        if finished {
            self.close_dialogue()?;
        }
        Ok(())
    }

    /// Finish/cancel the active dialogue, syncing state and entering victory
    /// when the quest has been completed.
    pub fn finish_dialogue(&mut self) -> Result<(), GameError> {
        self.close_dialogue()
    }

    fn close_dialogue(&mut self) -> Result<(), GameError> {
        if self.dialogue_session.is_some() {
            self.sync_dialogue_state()?;
        }
        self.dialogue_session = None;
        self.dialogue_graph_id.clear();
        if self.phase == Phase::Dialogue {
            if self.flag("quest_complete") && self.inventory_count("crystal") == 0 {
                self.quest_stage = 3;
                self.phase = Phase::Victory;
                if !self.victory_announced {
                    self.victory_announced = true;
                    self.event_queue.push(GameEvent::Victory);
                }
            } else {
                self.phase = Phase::Playing;
            }
        }
        Ok(())
    }

    /// Serialize the complete gameplay state to deterministic schema-1 JSON.
    ///
    /// The saved state is independent of the current UI phase: loading always
    /// restores an active [`Phase::Playing`] session.
    pub fn to_save_json(&self) -> Result<String, SaveError> {
        let mut root = JsonValue::object();
        insert_save_field(
            &mut root,
            "version",
            save_number(SAVE_SCHEMA_VERSION as f64, "version")?,
        )?;
        let entity_fields = [
            ("player", self.player_id),
            ("elder", self.elder_id),
            ("herbalist", self.herbalist_id),
            ("door", self.door_id),
            ("crystal", self.crystal_id),
        ];
        for (key, id) in entity_fields {
            let entity = self
                .world
                .entity(id)
                .ok_or_else(|| SaveError::InvalidEntity {
                    entity: key.to_owned(),
                    reason: "сущность отсутствует в мире".to_owned(),
                })?;
            insert_save_field(&mut root, key, entity_to_save_value(entity)?)?;
        }
        insert_save_field(&mut root, "door_open", JsonValue::Bool(self.is_door_open()))?;
        insert_save_field(
            &mut root,
            "inventory",
            inventory_to_save_value(&self.inventory)?,
        )?;
        insert_save_field(&mut root, "flags", flags_to_save_value(&self.flags)?)?;
        insert_save_field(
            &mut root,
            "quest_stage",
            save_number(f64::from(self.quest_stage), "quest_stage")?,
        )?;
        if self.steps_count > MAX_SAFE_SAVE_STEPS {
            return Err(SaveError::InvalidValue {
                field: "steps".to_owned(),
                reason: "слишком большое число шагов".to_owned(),
            });
        }
        insert_save_field(
            &mut root,
            "steps",
            save_number(self.steps_count as f64, "steps")?,
        )?;
        insert_save_field(
            &mut root,
            "elapsed",
            save_number(f64::from(self.elapsed_time), "elapsed")?,
        )?;
        json::to_string_pretty(&root).map_err(|error| SaveError::Json(error.to_string()))
    }

    /// Write [`Self::to_save_json`] to `path` (creating parent directories).
    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<(), SaveError> {
        let path = path.as_ref();
        let text = self.to_save_json()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|error| SaveError::Io(format!("{}: {error}", parent.display())))?;
            }
        }
        fs::write(path, text.as_bytes())
            .map_err(|error| SaveError::Io(format!("{}: {error}", path.display())))
    }

    /// Parse a schema-1 save document into a fresh [`Phase::Playing`] game.
    ///
    /// Validation is transactional: on any error no game state is produced.
    pub fn from_save_json(text: &str) -> Result<Self, SaveError> {
        let root = json::parse(text).map_err(|error| SaveError::Json(error.to_string()))?;
        if root.as_object().is_none() {
            return Err(SaveError::InvalidType {
                field: "сохранение".to_owned(),
                expected: "объект",
            });
        }
        let version_value = required_field(&root, "version", "сохранение")?;
        let version = parse_u64(version_value, "version")?;
        if version != SAVE_SCHEMA_VERSION {
            return Err(SaveError::UnsupportedVersion(version));
        }
        check_object_keys(
            &root,
            &[
                "version",
                "player",
                "elder",
                "herbalist",
                "door",
                "crystal",
                "door_open",
                "inventory",
                "flags",
                "quest_stage",
                "steps",
                "elapsed",
            ],
            "сохранение",
        )?;
        let player = parse_saved_entity(&root, "player")?;
        let elder = parse_saved_entity(&root, "elder")?;
        let herbalist = parse_saved_entity(&root, "herbalist")?;
        let door = parse_saved_entity(&root, "door")?;
        let crystal = parse_saved_entity(&root, "crystal")?;
        let door_open = parse_bool(
            required_field(&root, "door_open", "сохранение")?,
            "door_open",
        )?;
        let inventory = parse_inventory(required_field(&root, "inventory", "сохранение")?)?;
        let flags = parse_flags(required_field(&root, "flags", "сохранение")?)?;
        let quest_stage = parse_u32(
            required_field(&root, "quest_stage", "сохранение")?,
            "quest_stage",
        )?;
        if quest_stage > 3 {
            return Err(SaveError::InvalidValue {
                field: "quest_stage".to_owned(),
                reason: "стадия квеста должна быть в диапазоне 0..=3".to_owned(),
            });
        }
        let steps = parse_u64(required_field(&root, "steps", "сохранение")?, "steps")?;
        let elapsed = parse_f32(required_field(&root, "elapsed", "сохранение")?, "elapsed")?;
        if !elapsed.is_finite() || !(0.0..=1.0e8).contains(&elapsed) {
            return Err(SaveError::InvalidValue {
                field: "elapsed".to_owned(),
                reason: "время должно быть конечным и в диапазоне 0..=1e8".to_owned(),
            });
        }
        for (label, entity) in [
            ("player", &player),
            ("elder", &elder),
            ("herbalist", &herbalist),
            ("door", &door),
        ] {
            if !entity.active {
                return Err(SaveError::InvalidEntity {
                    entity: label.to_owned(),
                    reason: "обязательная сущность не может быть неактивной".to_owned(),
                });
            }
        }

        let flag = |name: &str| flags.get(name).copied().unwrap_or(false);
        let crystal_count = inventory.get("crystal").copied().unwrap_or(0);
        for item in ["key", "crystal", "herb"] {
            if inventory.get(item).copied().unwrap_or(0) > 1 {
                return Err(SaveError::InvalidValue {
                    field: format!("inventory.{item}"),
                    reason: "количество уникального предмета не может превышать 1".to_owned(),
                });
            }
        }
        if crystal.active && crystal_count > 0 {
            return Err(SaveError::InvalidState(
                "кристалл одновременно активен в мире и лежит в сумке".to_owned(),
            ));
        }
        if !crystal.active && crystal_count == 0 && quest_stage < 3 {
            return Err(SaveError::InvalidState(
                "неактивный кристалл отсутствует в сумке до завершения квеста".to_owned(),
            ));
        }
        if flag("quest_complete") && quest_stage != 3 {
            return Err(SaveError::InvalidState(
                "флаг quest_complete требует стадию квеста 3".to_owned(),
            ));
        }
        if quest_stage == 3 && !flag("quest_complete") {
            return Err(SaveError::InvalidState(
                "стадия 3 требует флаг quest_complete".to_owned(),
            ));
        }
        if quest_stage == 3 && crystal_count > 0 {
            return Err(SaveError::InvalidState(
                "завершённый квест не может хранить кристалл в сумке".to_owned(),
            ));
        }
        if quest_stage == 2 && crystal_count == 0 {
            return Err(SaveError::InvalidState(
                "стадия 2 требует кристалл в сумке".to_owned(),
            ));
        }
        if quest_stage == 1 && !flag("quest_started") {
            return Err(SaveError::InvalidState(
                "стадия 1 требует флаг quest_started".to_owned(),
            ));
        }

        let mut game = Game::new()
            .map_err(|error| SaveError::InvalidState(format!("не удалось создать мир: {error}")))?;
        if door_open {
            game.world
                .open_door(DOOR_TILE.0, DOOR_TILE.1)
                .map_err(|error| SaveError::InvalidState(format!("дверь карты: {error}")))?;
        }
        let placements = [
            ("player", game.player_id, &player),
            ("elder", game.elder_id, &elder),
            ("herbalist", game.herbalist_id, &herbalist),
            ("door", game.door_id, &door),
            ("crystal", game.crystal_id, &crystal),
        ];
        for (label, id, saved) in placements {
            game.world
                .set_entity_position(id, saved.position)
                .map_err(|error| SaveError::InvalidPosition {
                    entity: label.to_owned(),
                    reason: error.to_string(),
                })?;
            let entity = game
                .world
                .entity_mut(id)
                .ok_or_else(|| SaveError::InvalidEntity {
                    entity: label.to_owned(),
                    reason: "сущность отсутствует после создания мира".to_owned(),
                })?;
            entity.facing = Motor::rotation([0.0, 1.0, 0.0], saved.yaw).map_err(|error| {
                SaveError::InvalidValue {
                    field: format!("{label}.yaw"),
                    reason: format!("некорректный поворот: {error}"),
                }
            })?;
            entity.active = saved.active;
        }

        game.inventory = inventory;
        game.flags = flags;
        game.quest_stage = quest_stage;
        game.steps_count = steps;
        game.elapsed_time = elapsed;
        game.walk_distance = 0.0;
        game.player_moving = false;
        game.event_queue.clear();
        game.message.clear();
        game.message_time_left = 0.0;
        game.dialogue_session = None;
        game.dialogue_graph_id.clear();
        game.quest_started_announced = game.flag("quest_started");
        game.quest_completed_announced = game.flag("quest_complete");
        game.victory_announced = false;
        game.phase = Phase::Playing;
        game.started = true;
        Ok(game)
    }

    /// Read and parse a save file into a fresh [`Phase::Playing`] game.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, SaveError> {
        let text = read_save_file(path.as_ref())?;
        Self::from_save_json(&text)
    }

    /// Transactionally replace this game with a parsed save document.
    #[cfg(test)]
    pub fn restore_from_save_json(&mut self, text: &str) -> Result<(), SaveError> {
        let loaded = Self::from_save_json(text)?;
        *self = loaded;
        Ok(())
    }

    /// Transactionally replace this game with a save file. On error the
    /// current game (and phase/menu) is left unchanged.
    pub fn restore_from_path(&mut self, path: impl AsRef<Path>) -> Result<(), SaveError> {
        let loaded = Self::load_from_path(path)?;
        *self = loaded;
        Ok(())
    }
}

fn read_save_file(path: &Path) -> Result<String, SaveError> {
    fs::read_to_string(path).map_err(|error| {
        if error.kind() == ErrorKind::NotFound {
            SaveError::NotFound(path.display().to_string())
        } else {
            SaveError::Io(format!("{}: {error}", path.display()))
        }
    })
}

fn insert_save_field(object: &mut JsonValue, key: &str, value: JsonValue) -> Result<(), SaveError> {
    object
        .insert(key, value)
        .map_err(|error| SaveError::Json(error.to_string()))
}

fn save_number(value: f64, field: &str) -> Result<JsonValue, SaveError> {
    JsonValue::number(value).map_err(|_| SaveError::InvalidValue {
        field: field.to_owned(),
        reason: "значение должно быть конечным числом".to_owned(),
    })
}

fn entity_to_save_value(entity: &Entity) -> Result<JsonValue, SaveError> {
    let mut object = JsonValue::object();
    let positions = entity
        .position
        .iter()
        .map(|value| save_number(f64::from(*value), "entity.position"))
        .collect::<Result<Vec<_>, _>>()?;
    insert_save_field(&mut object, "position", JsonValue::Array(positions))?;
    let yaw = entity.facing_yaw();
    let yaw = if yaw == 0.0 { 0.0 } else { yaw };
    insert_save_field(
        &mut object,
        "yaw",
        save_number(f64::from(yaw), "entity.yaw")?,
    )?;
    insert_save_field(&mut object, "active", JsonValue::Bool(entity.active))?;
    Ok(object)
}

fn inventory_to_save_value(inventory: &BTreeMap<String, u32>) -> Result<JsonValue, SaveError> {
    let mut object = JsonValue::object();
    for (name, count) in inventory {
        validate_save_name(name, "inventory")?;
        insert_save_field(
            &mut object,
            name,
            save_number(f64::from(*count), "inventory")?,
        )?;
    }
    Ok(object)
}

fn flags_to_save_value(flags: &BTreeMap<String, bool>) -> Result<JsonValue, SaveError> {
    let mut object = JsonValue::object();
    for (name, value) in flags {
        validate_save_name(name, "flags")?;
        insert_save_field(&mut object, name, JsonValue::Bool(*value))?;
    }
    Ok(object)
}

fn check_object_keys(value: &JsonValue, allowed: &[&str], context: &str) -> Result<(), SaveError> {
    let entries = value.as_object().ok_or_else(|| SaveError::InvalidType {
        field: context.to_owned(),
        expected: "объект",
    })?;
    for (key, _) in entries {
        if !allowed.contains(&key.as_str()) {
            return Err(SaveError::UnknownField {
                context: context.to_owned(),
                field: key.clone(),
            });
        }
    }
    Ok(())
}

fn required_field<'a>(
    value: &'a JsonValue,
    key: &str,
    context: &str,
) -> Result<&'a JsonValue, SaveError> {
    value.get(key).ok_or_else(|| SaveError::MissingField {
        context: context.to_owned(),
        field: key.to_owned(),
    })
}

fn parse_bool(value: &JsonValue, field: &str) -> Result<bool, SaveError> {
    match value {
        JsonValue::Bool(value) => Ok(*value),
        _ => Err(SaveError::InvalidType {
            field: field.to_owned(),
            expected: "логическое значение",
        }),
    }
}

fn parse_u64(value: &JsonValue, field: &str) -> Result<u64, SaveError> {
    match value {
        JsonValue::Number(number)
            if number.is_finite()
                && *number >= 0.0
                && *number <= MAX_SAVE_INTEGER
                && number.fract() == 0.0 =>
        {
            Ok(*number as u64)
        }
        JsonValue::Number(_) => Err(SaveError::InvalidValue {
            field: field.to_owned(),
            reason: "ожидается неотрицательное целое число в безопасном диапазоне".to_owned(),
        }),
        _ => Err(SaveError::InvalidType {
            field: field.to_owned(),
            expected: "целое число",
        }),
    }
}

fn parse_u32(value: &JsonValue, field: &str) -> Result<u32, SaveError> {
    let number = parse_u64(value, field)?;
    u32::try_from(number).map_err(|_| SaveError::InvalidValue {
        field: field.to_owned(),
        reason: "значение выходит за диапазон u32".to_owned(),
    })
}

fn parse_f32(value: &JsonValue, field: &str) -> Result<f32, SaveError> {
    let JsonValue::Number(number) = value else {
        return Err(SaveError::InvalidType {
            field: field.to_owned(),
            expected: "число",
        });
    };
    let converted = *number as f32;
    if !number.is_finite() || !converted.is_finite() {
        return Err(SaveError::InvalidValue {
            field: field.to_owned(),
            reason: "число должно быть конечным".to_owned(),
        });
    }
    Ok(converted)
}

fn parse_position(value: &JsonValue, field: &str) -> Result<[f32; 3], SaveError> {
    let array = value.as_array().ok_or_else(|| SaveError::InvalidType {
        field: field.to_owned(),
        expected: "массив из трёх чисел",
    })?;
    if array.len() != 3 {
        return Err(SaveError::InvalidValue {
            field: field.to_owned(),
            reason: "позиция должна содержать ровно три координаты".to_owned(),
        });
    }
    let mut position = [0.0_f32; 3];
    for (axis, item) in array.iter().enumerate() {
        position[axis] = parse_f32(item, &format!("{field}[{axis}]"))?;
    }
    Ok(position)
}

struct SavedEntity {
    position: [f32; 3],
    yaw: f32,
    active: bool,
}

fn parse_saved_entity(root: &JsonValue, key: &str) -> Result<SavedEntity, SaveError> {
    let context = format!("сущность «{key}»");
    let value = required_field(root, key, "сохранение")?;
    check_object_keys(value, &["position", "yaw", "active"], &context)?;
    let position = parse_position(
        required_field(value, "position", &context)?,
        &format!("{key}.position"),
    )?;
    let yaw = parse_f32(
        required_field(value, "yaw", &context)?,
        &format!("{key}.yaw"),
    )?;
    if yaw.abs() > 1.0e6 {
        return Err(SaveError::InvalidValue {
            field: format!("{key}.yaw"),
            reason: "поворот вне допустимого диапазона".to_owned(),
        });
    }
    let active = parse_bool(
        required_field(value, "active", &context)?,
        &format!("{key}.active"),
    )?;
    Ok(SavedEntity {
        position,
        yaw,
        active,
    })
}

fn validate_save_name(name: &str, context: &str) -> Result<(), SaveError> {
    if name.is_empty()
        || name.chars().count() > MAX_SAVE_NAME_CHARS
        || name.chars().any(char::is_control)
    {
        return Err(SaveError::InvalidValue {
            field: context.to_owned(),
            reason: format!(
                "имя должно быть непустым, без управляющих символов и не длиннее {MAX_SAVE_NAME_CHARS} символов"
            ),
        });
    }
    Ok(())
}

fn parse_inventory(value: &JsonValue) -> Result<BTreeMap<String, u32>, SaveError> {
    let entries = value.as_object().ok_or_else(|| SaveError::InvalidType {
        field: "inventory".to_owned(),
        expected: "объект",
    })?;
    if entries.len() > MAX_SAVE_FILE_ENTRIES {
        return Err(SaveError::LimitExceeded {
            context: "предметов инвентаря".to_owned(),
            count: entries.len(),
            limit: MAX_SAVE_FILE_ENTRIES,
        });
    }
    let mut inventory = BTreeMap::new();
    for (name, item) in entries {
        validate_save_name(name, &format!("inventory.{name}"))?;
        let count = parse_u32(item, &format!("inventory.{name}"))?;
        let limit = match name.as_str() {
            "key" | "crystal" | "herb" => 1,
            "gold" => 1_000_000_000,
            _ => 1_000_000,
        };
        if count > limit {
            return Err(SaveError::InvalidValue {
                field: format!("inventory.{name}"),
                reason: format!("количество не может превышать {limit}"),
            });
        }
        inventory.insert(name.clone(), count);
    }
    inventory.entry("gold".to_owned()).or_insert(0);
    Ok(inventory)
}

fn parse_flags(value: &JsonValue) -> Result<BTreeMap<String, bool>, SaveError> {
    let entries = value.as_object().ok_or_else(|| SaveError::InvalidType {
        field: "flags".to_owned(),
        expected: "объект",
    })?;
    if entries.len() > MAX_SAVE_FLAGS {
        return Err(SaveError::LimitExceeded {
            context: "флагов".to_owned(),
            count: entries.len(),
            limit: MAX_SAVE_FLAGS,
        });
    }
    let mut flags = BTreeMap::new();
    for (name, flag) in entries {
        validate_save_name(name, &format!("flags.{name}"))?;
        let flag = parse_bool(flag, &format!("flags.{name}"))?;
        flags.insert(name.clone(), flag);
    }
    Ok(flags)
}

fn build_world(tile_map: TileMap) -> Result<IsoWorld, GameError> {
    let mut world = IsoWorld::new(tile_map);
    let player_pos = tile_center(PLAYER_START_TILE);
    let elder_pos = tile_center(ELDER_TILE);
    let herbalist_pos = tile_center(HERBALIST_TILE);
    let door_pos = tile_center(DOOR_TILE);
    let crystal_pos = tile_center(CRYSTAL_TILE);

    world.add_entity(EntityKind::Player, "Странник", player_pos, 0.28, 1.25)?;
    world.add_entity(
        EntityKind::Npc {
            dialogue: Some("elder".to_owned()),
        },
        "Старейшина Илья",
        elder_pos,
        0.3,
        1.0,
    )?;
    world.add_entity(
        EntityKind::Npc {
            dialogue: Some("herbalist".to_owned()),
        },
        "Травница Мила",
        herbalist_pos,
        0.3,
        1.0,
    )?;
    world.add_entity(EntityKind::Door, "Калитка", door_pos, 0.0, 1.0)?;
    world.add_entity(
        EntityKind::Item {
            item: "crystal".to_owned(),
        },
        "Лунный кристалл",
        crystal_pos,
        0.25,
        1.0,
    )?;
    Ok(world)
}

fn tile_center(tile: (i32, i32)) -> [f32; 3] {
    [
        (tile.0 as f32 + 0.5) * TILE_SIZE,
        0.0,
        (tile.1 as f32 + 0.5) * TILE_SIZE,
    ]
}

fn find_entity_id(world: &IsoWorld, dialogue: &str) -> Result<EntityId, GameError> {
    find_entity_by_kind(
        world,
        dialogue,
        |kind| matches!(kind, EntityKind::Npc { dialogue: Some(id) } if id == dialogue),
    )
}

fn find_entity_by_kind(
    world: &IsoWorld,
    label: &str,
    predicate: impl Fn(&EntityKind) -> bool,
) -> Result<EntityId, GameError> {
    world
        .entities()
        .iter()
        .find(|entity| predicate(&entity.kind))
        .map(|entity| entity.id)
        .ok_or_else(|| {
            GameError::InvalidDialogueState(format!("в мире отсутствует сущность «{label}»"))
        })
}

/// Convenience helper used by tests and tools: shortest path between grid cells.
#[cfg(test)]
pub fn path_between(
    map: &TileMap,
    start: (i32, i32),
    goal: (i32, i32),
) -> Result<Vec<(i32, i32)>, IsoError> {
    find_path(map, start, goal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use threetone::dialogue::DialogueEffect;

    fn started_game() -> Game {
        let mut game = Game::new().expect("game builds");
        assert_eq!(game.phase(), Phase::Menu);
        assert!(game.start_game());
        game
    }

    fn walk_to(game: &mut Game, position: [f32; 3]) {
        game.world
            .set_entity_position(game.player_id, position)
            .expect("test position is valid");
    }

    fn talk_to_elder_accept(game: &mut Game) {
        walk_to(game, [3.5, 0.0, 2.5]);
        game.interact().expect("interact with elder");
        assert_eq!(game.phase(), Phase::Dialogue);
        assert_eq!(game.dialogue_id(), Some("elder"));
        game.advance_dialogue_page().expect("second page");
        let view = game
            .dialogue_session()
            .and_then(|session| session.view())
            .expect("view exists");
        assert!(view.is_last_page);
        let index = view
            .choices
            .iter()
            .find(|choice| choice.available && choice.text.contains("помочь"))
            .expect("accept choice is available")
            .index;
        game.select_dialogue_choice(index).expect("select accept");
        assert_eq!(game.inventory_count("key"), 1);
        assert_eq!(game.quest_stage(), 1);
        assert!(game.flag("quest_started"));
        // Accept node has two pages and then ends.
        game.advance_dialogue_page().expect("page 2 of accept");
        assert_eq!(game.phase(), Phase::Dialogue);
        game.advance_dialogue_page().expect("end accept dialogue");
        assert_eq!(game.phase(), Phase::Playing);
    }

    fn finish_elder_delivery(game: &mut Game) {
        walk_to(game, [3.5, 0.0, 2.5]);
        game.interact().expect("elder interact");
        game.advance_dialogue_page().expect("second page");
        let index = game
            .dialogue_session()
            .and_then(|session| session.view())
            .expect("view")
            .choices
            .iter()
            .find(|choice| choice.available && choice.text.contains("Вот Лунный кристалл"))
            .expect("deliver choice is available")
            .index;
        game.select_dialogue_choice(index).expect("deliver crystal");
        assert_eq!(game.inventory_count("crystal"), 0);
        assert_eq!(game.inventory_count("gold"), 10);
        assert!(game.flag("quest_complete"));
        assert_eq!(game.quest_stage(), 3);
        assert_eq!(game.phase(), Phase::Dialogue);
        game.advance_dialogue_page().expect("thanks page 2");
        assert_eq!(game.phase(), Phase::Dialogue);
        game.advance_dialogue_page().expect("end thanks dialogue");
        assert_eq!(game.phase(), Phase::Victory);
    }

    fn has_cyrillic(text: &str) -> bool {
        text.chars()
            .any(|ch| ch == 'Ё' || ch == 'ё' || ('А'..='я').contains(&ch))
    }

    #[test]
    fn map_is_valid_and_start_positions_and_paths_are_connected() {
        let game = Game::new().expect("game");
        let map = game.world().map();
        assert_eq!(map.width(), 16);
        assert_eq!(map.height(), MAP_HEIGHT);
        assert!((map.tile_size() - TILE_SIZE).abs() < f32::EPSILON);
        assert_eq!(
            map.get(DOOR_TILE.0, DOOR_TILE.1),
            Some(Tile::Door { open: false })
        );
        assert_eq!(map.get(0, 0), Some(Tile::Wall));
        assert_eq!(map.get(2, 8), Some(Tile::Water));

        for (label, tile, mover) in [
            ("игрок", PLAYER_START_TILE, game.player_id()),
            ("старейшина", ELDER_TILE, game.elder_id()),
            ("травница", HERBALIST_TILE, game.herbalist_id()),
            ("кристалл", CRYSTAL_TILE, game.crystal_id()),
        ] {
            let center = tile_center(tile);
            assert!(
                map.in_bounds(tile.0, tile.1),
                "{label} должен быть в границах карты"
            );
            assert!(
                matches!(map.get(tile.0, tile.1), Some(Tile::Floor)),
                "{label} должен стоять на клетке пола"
            );
            assert!(
                game.world().can_occupy(mover, center, 0.28),
                "{label} должен стоять на проходимой клетке"
            );
        }
        assert!(map.in_bounds(DOOR_TILE.0, DOOR_TILE.1));
        let player_grid = map.world_to_grid(game.player_position()).expect("grid");
        assert_eq!(player_grid, PLAYER_START_TILE);
        let elder_grid = map.world_to_grid(tile_center(ELDER_TILE)).expect("grid");
        let herbalist_grid = map
            .world_to_grid(tile_center(HERBALIST_TILE))
            .expect("grid");
        let crystal_grid = map.world_to_grid(tile_center(CRYSTAL_TILE)).expect("grid");

        assert!(path_between(map, player_grid, elder_grid).is_ok());
        assert!(path_between(map, player_grid, herbalist_grid).is_ok());
        assert!(path_between(map, player_grid, (DOOR_TILE.0 - 1, DOOR_TILE.1)).is_ok());
        // Closed gate blocks both pathfinding and walking to the garden.
        assert!(path_between(map, player_grid, crystal_grid).is_err());

        let mut opened = game.clone();
        opened
            .world_mut()
            .open_door(DOOR_TILE.0, DOOR_TILE.1)
            .expect("open door");
        let map = opened.world().map();
        let there = path_between(map, player_grid, crystal_grid).expect("path to crystal");
        let back = path_between(map, crystal_grid, player_grid).expect("path back");
        assert!(there.len() > 10);
        assert_eq!(there.len(), back.len());
        assert!(there.contains(&DOOR_TILE));
        assert!(back.contains(&DOOR_TILE));
    }

    #[test]
    fn screen_input_maps_to_isometric_world_axes() {
        let right = screen_to_world(MoveInput::new(1.0, 0.0));
        assert!((right[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1.0e-5);
        assert!((right[1] + std::f32::consts::FRAC_1_SQRT_2).abs() < 1.0e-5);
        assert!(right[0] > 0.0 && right[1] < 0.0, "screen right ≈ (+X, -Z)");

        let down = screen_to_world(MoveInput::new(0.0, 1.0));
        assert!((down[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1.0e-5);
        assert!((down[1] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1.0e-5);
        assert!(down[0] > 0.0 && down[1] > 0.0, "screen down ≈ (+X, +Z)");

        let up = screen_to_world(MoveInput::new(0.0, -1.0));
        assert!(up[0] < 0.0 && up[1] < 0.0);
        let left = screen_to_world(MoveInput::new(-1.0, 0.0));
        assert!(left[0] < 0.0 && left[1] > 0.0);

        // Screen down-right maps exactly to +X; up-left maps to -X.
        let plus_x = screen_to_world(MoveInput::new(1.0, 1.0));
        assert!((plus_x[0] - 1.0).abs() < 1.0e-5 && plus_x[1].abs() < 1.0e-5);
        let minus_x = screen_to_world(MoveInput::new(-1.0, -1.0));
        assert!((minus_x[0] + 1.0).abs() < 1.0e-5 && minus_x[1].abs() < 1.0e-5);
        let plus_z = screen_to_world(MoveInput::new(-1.0, 1.0));
        assert!(plus_z[0].abs() < 1.0e-5 && (plus_z[1] - 1.0).abs() < 1.0e-5);

        let length = (right[0] * right[0] + right[1] * right[1]).sqrt();
        assert!((length - 1.0).abs() < 1.0e-5, "direction is normalized");
        assert_eq!(screen_to_world(MoveInput::new(0.0, 0.0)), [0.0, 0.0]);
        assert_eq!(
            screen_to_world(MoveInput::new(f32::NAN, f32::INFINITY)),
            [0.0, 0.0]
        );
    }

    #[test]
    fn movement_respects_walls_water_and_closed_or_open_gate() {
        let mut game = started_game();
        let dt = 1.0 / 60.0;

        // Walk in open ground: movement changes position and facing.
        walk_to(&mut game, [2.5, 0.0, 1.5]);
        let start = game.player_position();
        for _ in 0..30 {
            game.step(dt, MoveInput::new(1.0, 1.0)).expect("step +X");
        }
        let moved = game.player_position();
        assert!(moved[0] > start[0] + 0.8, "hero should move along +X");
        assert!((moved[2] - start[2]).abs() < 1.0e-3);
        assert!(game.steps_count() >= 1, "steps are accumulated");
        assert!(game.is_player_moving());

        // Wall to the west (tile x = 0): cannot pass into the wall.
        walk_to(&mut game, [1.5, 0.0, 3.5]);
        for _ in 0..120 {
            game.step(dt, MoveInput::new(-1.0, -1.0)).expect("step -X");
        }
        let at_wall = game.player_position();
        assert!(
            at_wall[0] >= 1.25,
            "radius 0.28 keeps hero out of wall tile"
        );
        assert!(at_wall[0] < 1.5, "hero tried to move west");

        // Water pond occupies tiles (2,8), (3,8), (2,9), (3,9).
        walk_to(&mut game, [4.4, 0.0, 8.5]);
        for _ in 0..120 {
            game.step(dt, MoveInput::new(-1.0, -1.0))
                .expect("step -X toward pond");
        }
        let at_water = game.player_position();
        assert!(at_water[0] >= 4.0 + 0.27, "water tile blocks the hero");
        // Sliding on Z still works along the pond edge.
        let before_slide = at_water;
        for _ in 0..20 {
            game.step(dt, MoveInput::new(0.0, 1.0)).expect("slide");
        }
        let slid = game.player_position();
        assert!(
            slid[2] > before_slide[2] + 0.2,
            "hero slides along blocked edge"
        );

        // Closed gate tile (8,4): the doorway blocks movement.
        walk_to(&mut game, [7.5, 0.0, 4.5]);
        for _ in 0..120 {
            game.step(dt, MoveInput::new(1.0, 1.0))
                .expect("step +X to gate");
        }
        let at_closed_gate = game.player_position();
        assert!(
            at_closed_gate[0] <= 8.0 - 0.27,
            "closed gate blocks the hero"
        );
        assert!(!game.is_door_open());

        // With the key the gate opens, then the same input passes through.
        game.inventory.insert("key".to_owned(), 1);
        game.interact().expect("open gate with key");
        assert!(game.is_door_open());
        for _ in 0..90 {
            game.step(dt, MoveInput::new(1.0, 1.0))
                .expect("step through gate");
        }
        let through = game.player_position();
        assert!(through[0] > 8.5, "open gate is traversable: {through:?}");
    }

    #[test]
    fn locked_gate_requires_key_and_toggles_with_key() {
        let mut game = started_game();
        walk_to(&mut game, [7.5, 0.0, 4.5]);
        assert_eq!(game.interaction_hint(), MESSAGE_DOOR_LOCKED);
        game.interact().expect("locked interact is not an error");
        assert!(!game.is_door_open(), "gate stays locked without key");
        let events = game.drain_events();
        assert!(
            events.contains(&GameEvent::DoorLocked),
            "DoorLocked emitted: {events:?}"
        );
        assert!(!events.contains(&GameEvent::DoorOpen));
        assert_eq!(game.message(), MESSAGE_DOOR_LOCKED);
        assert!(game.message().contains("заперта"));

        // Key from the elder's dialogue opens and closes the gate.
        game.inventory.insert("key".to_owned(), 1);
        assert_eq!(game.interaction_hint(), "[E] Открыть калитку");
        game.interact().expect("open gate");
        assert!(game.is_door_open());
        assert_eq!(game.message(), MESSAGE_DOOR_OPENED);
        assert_eq!(game.interaction_hint(), "[E] Закрыть калитку");
        assert_eq!(game.drain_events(), vec![GameEvent::DoorOpen]);

        game.interact().expect("close gate");
        assert!(!game.is_door_open());
        assert_eq!(game.message(), MESSAGE_DOOR_CLOSED);
        assert_eq!(game.drain_events(), vec![GameEvent::DoorOpen]);
        assert_eq!(game.inventory_count("key"), 1, "key is not consumed");
    }

    #[test]
    fn closing_gate_with_hero_on_doorway_tile_is_handled_gracefully() {
        let mut game = started_game();
        game.inventory.insert("key".to_owned(), 1);
        walk_to(&mut game, [7.5, 0.0, 4.5]);
        game.interact().expect("open gate");
        assert!(game.is_door_open());

        walk_to(&mut game, [8.5, 0.0, 4.5]);
        assert_eq!(game.interaction_hint(), "[E] Закрыть калитку");
        game.interact()
            .expect("closing a gate while standing in the doorway must not be fatal");
        assert!(
            game.is_door_open(),
            "gate stays open while the hero occupies the doorway"
        );
        assert_eq!(game.message(), MESSAGE_DOOR_BLOCKED);

        walk_to(&mut game, [7.5, 0.0, 4.5]);
        game.drain_events();
        game.interact().expect("close gate after leaving doorway");
        assert!(!game.is_door_open());
        assert_eq!(game.message(), MESSAGE_DOOR_CLOSED);
    }

    #[test]
    fn elder_dialogue_grants_key_events_and_pagination() {
        let mut game = started_game();
        walk_to(&mut game, [3.5, 0.0, 2.5]);
        assert_eq!(game.interaction_hint(), "[E] Поговорить: Старейшина Илья");
        game.interact().expect("open elder dialogue");
        assert_eq!(game.phase(), Phase::Dialogue);
        let events = game.drain_events();
        assert_eq!(events, vec![GameEvent::DialogueOpen("elder".to_owned())]);
        let view = game
            .dialogue_session()
            .and_then(|s| s.view())
            .expect("view");
        assert_eq!(view.page_index, 0);
        assert_eq!(view.page_count, 2, "elder start node has multiple pages");
        assert!(!view.is_last_page);

        // Choices are not selectable before the last page.
        let err = game.select_dialogue_choice(0).expect_err("not last page");
        assert!(matches!(
            err,
            GameError::Dialogue(DialogueError::NotLastPage { .. })
        ));
        game.advance_dialogue_page().expect("next page");
        let view = game
            .dialogue_session()
            .and_then(|s| s.view())
            .expect("view");
        assert!(view.is_last_page);

        // Out-of-range and unavailable choices are rejected without mutation.
        let available_test = game
            .dialogue_session()
            .expect("session")
            .view()
            .expect("view")
            .choices
            .clone();
        let deliver_index = available_test
            .iter()
            .find(|choice| !choice.available && choice.text.contains("Вот Лунный"))
            .expect("crystal choice exists but is unavailable");
        let err = game
            .select_dialogue_choice(deliver_index.index)
            .expect_err("unavailable choice rejected");
        assert!(matches!(
            err,
            GameError::Dialogue(DialogueError::ChoiceUnavailable { .. })
        ));
        let err = game
            .select_dialogue_choice(99)
            .expect_err("invalid index rejected");
        assert!(matches!(
            err,
            GameError::Dialogue(DialogueError::InvalidChoiceIndex { .. })
        ));
        assert!(!game.flag("quest_complete"));
        assert_eq!(game.inventory_count("key"), 0);

        let accept_index = available_test
            .iter()
            .find(|choice| choice.available && choice.text.contains("Чем я могу помочь"))
            .expect("accept choice")
            .index;
        game.select_dialogue_choice(accept_index)
            .expect("accept quest");
        assert_eq!(game.inventory_count("key"), 1);
        assert_eq!(game.quest_stage(), 1);
        assert!(game.flag("quest_started"));
        let events = game.drain_events();
        assert!(
            events.contains(&GameEvent::QuestStarted),
            "events: {events:?}"
        );
        assert!(events.contains(&GameEvent::DialogueBlip));
        assert_eq!(game.message(), MESSAGE_QUEST_STARTED);

        // Finishing the accept node closes the dialogue back into Playing.
        game.advance_dialogue_page().expect("accept page 2");
        game.advance_dialogue_page().expect("accept ends");
        assert_eq!(game.phase(), Phase::Playing);
        assert!(game.dialogue_session().is_none());
        assert_eq!(game.inventory_count("key"), 1);
    }

    #[test]
    fn full_quest_flow_reaches_victory() {
        let mut game = started_game();
        talk_to_elder_accept(&mut game);
        let events_after_accept = game.drain_events();
        assert!(events_after_accept.contains(&GameEvent::QuestStarted));

        // Repeat conversation while carrying the key: reminder branch, no extra key.
        walk_to(&mut game, [3.5, 0.0, 2.5]);
        game.interact().expect("repeat elder talk");
        game.advance_dialogue_page().expect("last page");
        let view = game
            .dialogue_session()
            .and_then(|s| s.view())
            .expect("view");
        let accept_choice = view
            .choices
            .iter()
            .find(|choice| choice.text.contains("Чем я могу помочь"))
            .expect("accept choice listed");
        assert!(
            !accept_choice.available,
            "accept is unavailable after start"
        );
        let reminder = view
            .choices
            .iter()
            .find(|choice| choice.available && choice.text.contains("иду за кристаллом"))
            .expect("reminder choice available");
        game.select_dialogue_choice(reminder.index)
            .expect("reminder");
        let reminder_choice = game
            .dialogue_session()
            .and_then(|session| session.view())
            .expect("reminder view")
            .choices
            .iter()
            .find(|choice| choice.available)
            .expect("reminder has an exit choice")
            .index;
        game.select_dialogue_choice(reminder_choice)
            .expect("end reminder");
        assert_eq!(game.phase(), Phase::Playing);
        assert_eq!(game.inventory_count("key"), 1, "key is not duplicated");
        let repeat_events = game.drain_events();
        assert!(
            !repeat_events.contains(&GameEvent::QuestStarted),
            "QuestStarted is not re-emitted: {repeat_events:?}"
        );

        // Open the gate, walk to the crystal and pick it up.
        walk_to(&mut game, [7.5, 0.0, 4.5]);
        game.interact().expect("open gate");
        assert!(game.is_door_open());
        walk_to(&mut game, [11.5, 0.0, 8.5]);
        assert_eq!(game.interaction_hint(), "[E] Взять: Лунный кристалл");
        game.interact().expect("pick up crystal");
        assert_eq!(game.inventory_count("crystal"), 1);
        assert_eq!(game.quest_stage(), 2);
        assert!(!game.is_crystal_available());
        let pickup_events = game.drain_events();
        assert!(pickup_events.contains(&GameEvent::DoorOpen));
        assert!(pickup_events.contains(&GameEvent::Pickup("crystal".to_owned())));

        // Repeated pickup is a no-op: entity is deactivated, no event or count.
        game.interact().expect("repeat pickup is a no-op");
        assert_eq!(game.inventory_count("crystal"), 1);
        assert!(
            game.drain_events().is_empty(),
            "repeat pickup emits nothing"
        );

        // Return to elder and hand over the crystal.
        walk_to(&mut game, [3.5, 0.0, 2.5]);
        game.interact().expect("open delivery dialogue");
        game.advance_dialogue_page().expect("second page");
        let view = game
            .dialogue_session()
            .and_then(|s| s.view())
            .expect("view");
        assert!(view.is_last_page);
        let deliver = view
            .choices
            .iter()
            .find(|choice| choice.available && choice.text.contains("Вот Лунный кристалл"))
            .expect("deliver choice available");
        assert!(
            view.choices
                .iter()
                .any(|choice| !choice.available && choice.text.contains("иду за кристаллом")),
            "reminder is unavailable while carrying the crystal"
        );
        game.select_dialogue_choice(deliver.index).expect("deliver");
        assert_eq!(game.inventory_count("crystal"), 0);
        assert_eq!(game.inventory_count("gold"), 10);
        assert!(game.flag("quest_complete"));
        assert_eq!(game.quest_stage(), 3);
        let delivery_events = game.drain_events();
        assert!(delivery_events.contains(&GameEvent::QuestCompleted));
        assert!(
            delivery_events.contains(&GameEvent::Sfx("thanks".to_owned())),
            "on_enter sfx event is mapped: {delivery_events:?}"
        );
        assert!(!delivery_events.contains(&GameEvent::Victory));

        // Two thank-you pages then victory on dialogue end.
        game.advance_dialogue_page().expect("thanks page 2");
        assert_eq!(game.phase(), Phase::Dialogue);
        game.advance_dialogue_page().expect("finish thanks");
        assert_eq!(game.phase(), Phase::Victory);
        let victory_events = game.drain_events();
        assert!(victory_events.contains(&GameEvent::Victory));
        assert!(game.bag_text().contains("Золото: 10"));
        assert!(game.quest_text().contains("выполнено"));

        // After victory the victory event is not emitted again on further frames.
        game.after_dialogue_frame(&[], false).expect("no-op frame");
        assert!(game.drain_events().is_empty());
        assert_eq!(game.phase(), Phase::Victory);
    }

    #[test]
    fn herbalist_gives_flavor_and_one_herb_without_breaking_quest() {
        let mut game = started_game();
        walk_to(&mut game, [6.5, 0.0, 3.5]);
        assert_eq!(game.interaction_hint(), "[E] Поговорить: Травница Мила");
        game.interact().expect("talk to herbalist");
        assert_eq!(game.dialogue_id(), Some("herbalist"));
        let view = game
            .dialogue_session()
            .and_then(|s| s.view())
            .expect("view");
        let herb_choice = view
            .choices
            .iter()
            .find(|choice| choice.available && choice.text.contains("трав"))
            .expect("herb choice");
        assert!(!view
            .choices
            .iter()
            .any(|choice| choice.text.contains("Расскажи") && choice.available));
        game.select_dialogue_choice(herb_choice.index)
            .expect("take herb");
        assert_eq!(game.inventory_count("herb"), 1);
        assert!(game.flag("herb_taken"));
        let events = game.drain_events();
        assert!(events.contains(&GameEvent::Sfx("herb".to_owned())));
        assert!(events.contains(&GameEvent::HerbReceived));
        assert_eq!(game.message(), MESSAGE_HERB_RECEIVED);
        // The herb node has one page with one choice leading to the end.
        game.select_dialogue_choice(0).expect("end herb dialogue");
        assert_eq!(game.phase(), Phase::Playing);
        assert_eq!(game.inventory_count("herb"), 1);

        // Repeat talk: the herb choice is now unavailable and herbs are not duplicated.
        game.interact().expect("repeat talk");
        let view = game
            .dialogue_session()
            .and_then(|s| s.view())
            .expect("view");
        let herb_again = view
            .choices
            .iter()
            .find(|choice| choice.text.contains("Дашь"))
            .expect("herb choice listed");
        assert!(!herb_again.available);
        let err = game
            .select_dialogue_choice(herb_again.index)
            .expect_err("herb choice unavailable");
        assert!(matches!(
            err,
            GameError::Dialogue(DialogueError::ChoiceUnavailable { .. })
        ));
        assert_eq!(game.inventory_count("herb"), 1);
        assert_eq!(game.quest_stage(), 0);
        game.finish_dialogue().expect("cancel dialogue");
        assert_eq!(game.phase(), Phase::Playing);
    }

    #[test]
    fn invalid_actions_and_invalid_dialogues_are_rejected() {
        let mut game = Game::new().expect("game");
        assert_eq!(game.phase(), Phase::Menu);
        game.interact().expect("interact in menu is a no-op");
        assert!(game.drain_events().is_empty());
        assert!(game.start_dialogue_for_nearby().expect("no nearby in menu") == false);
        let err = game
            .start_dialogue("elder")
            .expect_err("dialogue in menu rejected");
        assert!(matches!(err, GameError::InvalidPhase { .. }));

        assert!(game.start_game());
        // No target nearby -> interact is a no-op.
        game.interact().expect("interact without target");
        assert!(game.drain_events().is_empty());
        assert!(!game.start_dialogue_for_nearby().expect("no nearby npc"));

        let err = game.start_dialogue("unknown").expect_err("unknown id");
        assert!(matches!(err, GameError::UnknownDialogue(id) if id == "unknown"));
        assert_eq!(game.phase(), Phase::Playing);
        assert!(game.dialogue_session().is_none());

        // Selecting/advancing without a session is a typed error.
        let err = game.select_dialogue_choice(0).expect_err("no session");
        assert!(matches!(err, GameError::NoActiveDialogue));
        let err = game.advance_dialogue_page().expect_err("no session");
        assert!(matches!(err, GameError::NoActiveDialogue));

        // Invalid JSON and invalid schema are rejected by the strict parser.
        assert!(DialogueGraph::from_json("{не json").is_err());
        assert!(DialogueGraph::from_json(
            "{\"version\": 1, \"start\": \"a\", \"nodes\": [], \"extra\": 1}"
        )
        .is_err());
        assert!(
            DialogueGraph::from_json("{\"version\": 2, \"start\": \"a\", \"nodes\": []}").is_err()
        );
        // A node-level "conditions" field is not part of schema 1.
        assert!(DialogueGraph::from_json(
            r#"{"version":1,"start":"a","nodes":[{"id":"a","speaker":"Тест","lines":["Привет"],"conditions":{"type":"flag","name":"x"}}]}"#
        )
        .is_err());

        // Invalid step delta is rejected without mutating state.
        let before = game.player_position();
        let err = game
            .step(f32::NAN, MoveInput::new(1.0, 0.0))
            .expect_err("NaN dt");
        assert!(matches!(err, GameError::InvalidDelta(_)));
        let err = game
            .step(-0.1, MoveInput::new(1.0, 0.0))
            .expect_err("negative dt");
        assert!(matches!(err, GameError::InvalidDelta(_)));
        assert_eq!(game.player_position(), before);
        assert_eq!(game.elapsed_time(), 0.0);

        // Paused steps do not advance time or position.
        walk_to(&mut game, [2.5, 0.0, 2.5]);
        assert!(game.pause());
        assert_eq!(game.phase(), Phase::Paused);
        game.step(1.0 / 60.0, MoveInput::new(1.0, 0.0))
            .expect("paused step ok");
        assert_eq!(game.player_position(), [2.5, 0.0, 2.5]);
        assert_eq!(game.elapsed_time(), 0.0);
        assert!(game.resume());
        assert_eq!(game.phase(), Phase::Playing);

        // Starting a second dialogue while one is open is rejected.
        walk_to(&mut game, [3.5, 0.0, 2.5]);
        game.interact().expect("open elder");
        let err = game
            .start_dialogue("herbalist")
            .expect_err("already active");
        assert!(matches!(err, GameError::DialogueAlreadyActive));
    }

    #[test]
    fn determinism_and_restart_reset_everything() {
        let mut first = started_game();
        let mut second = started_game();
        let inputs = [
            MoveInput::new(1.0, 0.0),
            MoveInput::new(1.0, 1.0),
            MoveInput::new(0.0, 1.0),
            MoveInput::new(-1.0, 1.0),
            MoveInput::new(-1.0, 0.0),
        ];
        for round in 0..60 {
            let input = inputs[round % inputs.len()];
            first.step(1.0 / 60.0, input).expect("first step");
            second.step(1.0 / 60.0, input).expect("second step");
        }
        assert_eq!(first.player_position(), second.player_position());
        assert_eq!(
            first.elapsed_time().to_bits(),
            second.elapsed_time().to_bits()
        );
        assert_eq!(first.steps_count(), second.steps_count());
        assert_eq!(first.drain_events(), second.drain_events());
        assert!(first.steps_count() >= 1);

        // Complete the whole quest on `first`, then restart it.
        talk_to_elder_accept(&mut first);
        walk_to(&mut first, [7.5, 0.0, 4.5]);
        first.interact().expect("open");
        walk_to(&mut first, [11.5, 0.0, 8.5]);
        first.interact().expect("pickup");
        finish_elder_delivery(&mut first);
        assert_eq!(first.phase(), Phase::Victory);
        assert_eq!(first.inventory_count("gold"), 10);

        first.restart().expect("restart");
        assert_eq!(first.phase(), Phase::Menu);
        assert_eq!(first.quest_stage(), 0);
        assert_eq!(first.steps_count(), 0);
        assert_eq!(first.elapsed_time(), 0.0);
        assert_eq!(first.player_position(), tile_center(PLAYER_START_TILE));
        assert_eq!(first.inventory_count("key"), 0);
        assert_eq!(first.inventory_count("crystal"), 0);
        assert_eq!(first.inventory_count("herb"), 0);
        assert_eq!(first.inventory_count("gold"), 0);
        assert!(!first.flag("quest_started"));
        assert!(!first.flag("quest_complete"));
        assert!(!first.is_door_open());
        assert!(first.is_crystal_available());
        assert!(first.dialogue_session().is_none());
        assert!(first.drain_events().is_empty());
        assert!(first.message().is_empty());
        assert!(first.bag_text().contains("пуста"));

        // After restart the full flow works again and yields the same result.
        assert!(first.start_game());
        talk_to_elder_accept(&mut first);
        assert_eq!(first.inventory_count("key"), 1);
        assert_eq!(first.quest_stage(), 1);
    }

    #[test]
    fn russian_texts_and_dialogue_json_are_valid_and_cyrillic() {
        for text in QUEST_STAGE_TEXTS {
            assert!(has_cyrillic(text), "quest text must be Russian: {text}");
        }
        let game = Game::new().expect("game");
        assert!(has_cyrillic(&game.quest_text()));
        assert!(has_cyrillic(&game.bag_text()));
        assert!(has_cyrillic(MESSAGE_DOOR_LOCKED));
        assert!(has_cyrillic(MESSAGE_DOOR_OPENED));
        assert!(has_cyrillic(MESSAGE_CRYSTAL_FOUND));
        assert_eq!(game.quest_text(), QUEST_STAGE_TEXTS[0]);
        assert!(!game.quest_text().is_empty());
        assert!(MESSAGE_DOOR_LOCKED.contains("Калитка заперта. Нужен ключ."));

        let elder = DialogueGraph::from_json(DIALOGUE_ELDER_JSON).expect("elder JSON parses");
        let herbalist =
            DialogueGraph::from_json(DIALOGUE_HERBALIST_JSON).expect("herbalist JSON parses");
        assert_eq!(elder.version, 1);
        assert_eq!(elder.start.as_deref(), Some("start"));
        assert_eq!(herbalist.start.as_deref(), Some("start"));

        let mut has_multi_page = false;
        let mut has_click_condition = false;
        let mut has_give_key = false;
        let mut has_take_crystal = false;
        let mut has_add_gold = false;
        let mut has_emit_started = false;
        let mut has_emit_completed = false;
        let mut speakers = Vec::new();
        for graph in [&elder, &herbalist] {
            for node in &graph.nodes {
                speakers.push(node.speaker.clone());
                assert!(
                    has_cyrillic(&node.speaker),
                    "speaker must be Russian: {}",
                    node.speaker
                );
                if node.lines.len() >= 2 {
                    has_multi_page = true;
                }
                for line in &node.lines {
                    assert!(has_cyrillic(line), "line must be Russian: {line}");
                }
                for effect in &node.on_enter {
                    if let DialogueEffect::EmitEvent { name } = effect {
                        assert!(name.starts_with("sfx."), "on_enter event: {name}");
                    }
                }
                for choice in &node.choices {
                    assert!(has_cyrillic(&choice.text));
                    if choice.condition.is_some() {
                        has_click_condition = true;
                    }
                    for effect in &choice.effects {
                        match effect {
                            DialogueEffect::GiveItem { name, count }
                                if name == "key" && *count == 1 =>
                            {
                                has_give_key = true;
                            }
                            DialogueEffect::TakeItem { name, count }
                                if name == "crystal" && *count == 1 =>
                            {
                                has_take_crystal = true;
                            }
                            DialogueEffect::AddVar { name, delta }
                                if name == "gold" && *delta == 10 =>
                            {
                                has_add_gold = true;
                            }
                            DialogueEffect::EmitEvent { name } if name == "quest.started" => {
                                has_emit_started = true;
                            }
                            DialogueEffect::EmitEvent { name } if name == "quest.completed" => {
                                has_emit_completed = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        assert!(has_multi_page, "at least one node has multiple pages");
        assert!(
            has_click_condition,
            "conditions use the schema `condition` field"
        );
        assert!(has_give_key);
        assert!(has_take_crystal);
        assert!(has_add_gold);
        assert!(has_emit_started);
        assert!(has_emit_completed);
        assert!(speakers.iter().any(|s| s.contains("Старейшина Илья")));
        assert!(speakers.iter().any(|s| s.contains("Травница Мила")));
    }

    #[test]
    fn event_queue_click_dedup_and_footsteps() {
        let mut game = started_game();
        game.notify_ui_click();
        game.notify_ui_click();
        assert_eq!(game.drain_events(), vec![GameEvent::UiClick]);
        assert!(game.drain_events().is_empty(), "drain clears the queue");
        game.notify_ui_click();
        assert_eq!(game.drain_events(), vec![GameEvent::UiClick]);

        walk_to(&mut game, [1.5, 0.0, 1.5]);
        let dt = 1.0 / 60.0;
        // Walk 2 seconds along +X in free floor (tile row 1 has floor x=1..7).
        for _ in 0..120 {
            game.step(dt, MoveInput::new(1.0, 1.0)).expect("walk");
        }
        let events = game.drain_events();
        let steps = events.iter().filter(|e| **e == GameEvent::Step).count();
        assert!(steps >= 5, "expected several Step events, got {steps}");
        assert_eq!(game.steps_count(), steps as u64);
        assert!((game.elapsed_time() - 2.0).abs() < 0.05);

        // Blocked movement emits no Step events.
        walk_to(&mut game, [1.5, 0.0, 3.5]);
        for _ in 0..120 {
            game.step(dt, MoveInput::new(-1.0, -1.0))
                .expect("push wall");
        }
        let blocked_events = game.drain_events();
        assert!(
            !blocked_events.contains(&GameEvent::Step),
            "blocked movement must not emit footsteps"
        );
        assert_eq!(game.steps_count(), steps as u64);
    }

    #[test]
    fn dialogue_scripted_sfx_events_are_mapped_and_unknown_ignored() {
        let mut game = started_game();
        game.process_dialogue_events(&[
            DialogueEvent {
                name: "sfx.click".to_owned(),
            },
            DialogueEvent {
                name: "sfx.door".to_owned(),
            },
            DialogueEvent {
                name: "unknown.event".to_owned(),
            },
        ]);
        assert_eq!(
            game.drain_events(),
            vec![
                GameEvent::Sfx("click".to_owned()),
                GameEvent::Sfx("door".to_owned())
            ]
        );

        // Quest events are announced once even if emitted twice.
        game.process_dialogue_events(&[
            DialogueEvent {
                name: "quest.started".to_owned(),
            },
            DialogueEvent {
                name: "quest.started".to_owned(),
            },
        ]);
        let events = game.drain_events();
        assert_eq!(events, vec![GameEvent::QuestStarted]);
        assert_eq!(game.quest_stage(), 1);
        assert!(game.flag("quest_started"));
    }

    fn assert_same_playing_state(left: &Game, right: &Game) {
        assert_eq!(left.phase(), Phase::Playing);
        assert_eq!(right.phase(), Phase::Playing);
        for (left_id, right_id) in [
            (left.player_id(), right.player_id()),
            (left.elder_id(), right.elder_id()),
            (left.herbalist_id(), right.herbalist_id()),
            (left.door_id(), right.door_id()),
            (left.crystal_id(), right.crystal_id()),
        ] {
            let a = left.world().entity(left_id).expect("left entity");
            let b = right.world().entity(right_id).expect("right entity");
            for axis in 0..3 {
                assert!(
                    (a.position[axis] - b.position[axis]).abs() < 1.0e-4,
                    "position mismatch on axis {axis}: {:?} vs {:?}",
                    a.position,
                    b.position
                );
            }
            assert_eq!(a.active, b.active, "entity active mismatch");
            let dyaw = (a.facing_yaw() - b.facing_yaw()).abs();
            let wrapped = dyaw.min(std::f32::consts::TAU - dyaw);
            assert!(wrapped < 1.0e-3, "yaw mismatch {dyaw}");
        }
        assert_eq!(left.is_door_open(), right.is_door_open());
        assert_eq!(left.is_crystal_available(), right.is_crystal_available());
        assert_eq!(left.inventory, right.inventory);
        assert_eq!(left.flags, right.flags);
        assert_eq!(left.quest_stage(), right.quest_stage());
        assert_eq!(left.steps_count(), right.steps_count());
        assert!(
            (left.elapsed_time() - right.elapsed_time()).abs() < 1.0e-5,
            "elapsed mismatch {} vs {}",
            left.elapsed_time(),
            right.elapsed_time()
        );
        assert_eq!(left.bag_text(), right.bag_text());
        assert_eq!(left.quest_text(), right.quest_text());
        assert_eq!(left.interaction_hint(), right.interaction_hint());
    }

    #[test]
    fn menu_starts_first_has_no_progress_and_menu_preserves_session() {
        let mut game = Game::new().expect("game");
        assert_eq!(game.phase(), Phase::Menu);
        assert!(!game.has_saveable_progress());
        // A save document can always be produced, and loads into Playing.
        let fresh_json = game.to_save_json().expect("fresh save json");
        let loaded_fresh = Game::from_save_json(&fresh_json).expect("fresh save loads");
        assert_eq!(loaded_fresh.phase(), Phase::Playing);
        assert_eq!(loaded_fresh.quest_stage(), 0);
        assert!(loaded_fresh.has_saveable_progress());

        assert!(game.start_game());
        assert!(game.has_saveable_progress());
        talk_to_elder_accept(&mut game);
        walk_to(&mut game, [2.5, 0.0, 1.5]);
        for _ in 0..30 {
            game.step(1.0 / 60.0, MoveInput::new(1.0, 1.0))
                .expect("move");
        }
        assert_eq!(game.inventory_count("key"), 1);
        assert!(game.elapsed_time() > 0.0);
        assert!(game.steps_count() > 0);

        // Returning to the menu preserves the session so it can be saved.
        game.go_to_menu();
        assert_eq!(game.phase(), Phase::Menu);
        assert!(game.has_saveable_progress());
        assert_eq!(game.inventory_count("key"), 1);
        assert_eq!(game.quest_stage(), 1);
        assert!(game.start_game());
        assert_eq!(game.inventory_count("key"), 1);

        game.restart().expect("restart");
        assert_eq!(game.phase(), Phase::Menu);
        assert!(!game.has_saveable_progress());
        assert_eq!(game.inventory_count("key"), 0);
        assert_eq!(game.steps_count(), 0);
        assert_eq!(game.elapsed_time(), 0.0);
    }

    #[test]
    fn save_load_round_trip_on_quest_stages_and_continue_to_victory() {
        let mut game = started_game();
        talk_to_elder_accept(&mut game);
        walk_to(&mut game, [2.5, 0.0, 1.5]);
        for _ in 0..45 {
            game.step(1.0 / 60.0, MoveInput::new(1.0, 1.0))
                .expect("walk");
        }
        let key_stage_json = game.to_save_json().expect("serialize key stage");
        assert_eq!(
            key_stage_json,
            game.to_save_json().expect("serialize again"),
            "serialization is deterministic"
        );
        assert_eq!(
            json::parse(&key_stage_json)
                .expect("valid json")
                .get("version")
                .and_then(JsonValue::as_u64),
            Some(1)
        );
        let mut loaded = Game::from_save_json(&key_stage_json).expect("load key stage");
        assert_same_playing_state(&game, &loaded);
        assert_eq!(loaded.inventory_count("key"), 1);
        assert!(!loaded.is_door_open());
        assert!(loaded.is_crystal_available());

        // Continue from the loaded state: open the gate and take the crystal.
        walk_to(&mut loaded, [7.5, 0.0, 4.5]);
        loaded.interact().expect("open gate");
        assert!(loaded.is_door_open());
        walk_to(&mut loaded, [11.5, 0.0, 8.5]);
        loaded.interact().expect("take crystal");
        assert_eq!(loaded.quest_stage(), 2);
        assert_eq!(loaded.inventory_count("crystal"), 1);
        assert!(!loaded.is_crystal_available());

        let crystal_stage_json = loaded.to_save_json().expect("serialize crystal stage");
        let mut crystal_loaded =
            Game::from_save_json(&crystal_stage_json).expect("load crystal stage");
        assert_same_playing_state(&loaded, &crystal_loaded);
        assert_eq!(crystal_loaded.inventory_count("crystal"), 1);
        assert!(!crystal_loaded.is_crystal_available());
        assert!(crystal_loaded.is_door_open());

        // Deliver the crystal and finish the quest from the loaded session.
        finish_elder_delivery(&mut crystal_loaded);
        assert_eq!(crystal_loaded.phase(), Phase::Victory);
        assert_eq!(crystal_loaded.inventory_count("crystal"), 0);
        assert_eq!(crystal_loaded.inventory_count("gold"), 10);
        assert!(crystal_loaded.flag("quest_complete"));
        assert_eq!(crystal_loaded.quest_stage(), 3);

        // A completed save loads back into Playing with all flags intact.
        let completed_json = crystal_loaded.to_save_json().expect("serialize completed");
        let completed_loaded = Game::from_save_json(&completed_json).expect("load completed");
        assert_eq!(completed_loaded.phase(), Phase::Playing);
        assert_eq!(completed_loaded.quest_stage(), 3);
        assert_eq!(completed_loaded.inventory_count("gold"), 10);
        assert_eq!(completed_loaded.inventory_count("crystal"), 0);
        assert!(completed_loaded.flag("quest_complete"));
        assert!(!completed_loaded.is_crystal_available());
    }

    #[test]
    fn save_load_errors_are_typed_russian_and_do_not_mutate_game() {
        let mut game = started_game();
        talk_to_elder_accept(&mut game);
        walk_to(&mut game, [2.5, 0.0, 1.5]);
        game.step(1.0 / 60.0, MoveInput::new(1.0, 1.0))
            .expect("step");
        let snapshot = game.to_save_json().expect("snapshot json");
        let phase_before = game.phase();

        let missing_path = std::env::temp_dir()
            .join("opencode")
            .join("iso_rpg_нет_такого_сохранения_003.json");
        let missing = Game::load_from_path(&missing_path).expect_err("missing file");
        assert!(matches!(missing, SaveError::NotFound(_)));
        assert!(has_cyrillic(&missing.to_string()));
        let restore_missing = game
            .restore_from_path(&missing_path)
            .expect_err("missing restore");
        assert!(matches!(restore_missing, SaveError::NotFound(_)));
        assert_eq!(game.phase(), phase_before);
        assert_eq!(game.to_save_json().expect("unchanged"), snapshot);

        let bad_documents: Vec<(String, fn(&SaveError) -> bool)> = vec![
            ("{ это не json".to_owned(), |error| {
                matches!(error, SaveError::Json(_))
            }),
            ("{\"version\": 2}".to_owned(), |error| {
                matches!(error, SaveError::UnsupportedVersion(2))
            }),
            ("{}".to_owned(), |error| {
                matches!(error, SaveError::MissingField { .. })
            }),
            ("{\"version\": \"1\"}".to_owned(), |error| {
                matches!(error, SaveError::InvalidType { .. })
            }),
            (
                "{\"version\": 1, \"unknown_field\": 0}".to_owned(),
                |error| matches!(error, SaveError::UnknownField { .. }),
            ),
            (
                snapshot.replacen(" \"version\": 1", " \"version\": 1,\n \"unknown\": 0", 1),
                |error| matches!(error, SaveError::UnknownField { .. }),
            ),
            (
                snapshot.replacen("\"version\": 1", "\"version\": 2", 1),
                |error| matches!(error, SaveError::UnsupportedVersion(2)),
            ),
            (
                snapshot.replacen("\"elapsed\":", "\"elapsed\": NaN, \"ignored\":", 1),
                |error| matches!(error, SaveError::Json(_)),
            ),
            (snapshot.replacen("\"key\": 1", "\"key\": -1", 1), |error| {
                matches!(error, SaveError::InvalidValue { .. })
            }),
            (snapshot.replace("2.5", "999.0"), |error| {
                matches!(error, SaveError::InvalidPosition { .. })
            }),
        ];
        for (document, predicate) in bad_documents {
            let from_result = Game::from_save_json(&document);
            let error = match from_result {
                Ok(_) => panic!("document must be rejected"),
                Err(error) => error,
            };
            assert!(predicate(&error), "unexpected error: {error:?} ({error})");
            assert!(
                has_cyrillic(&error.to_string()),
                "error must be Russian: {error}"
            );
            let restore_result = game.restore_from_save_json(&document);
            assert!(restore_result.is_err());
            assert_eq!(game.phase(), phase_before);
            assert_eq!(game.to_save_json().expect("still unchanged"), snapshot);
        }

        // Duplicate keys and non-finite numbers are strict parse errors.
        assert!(matches!(
            Game::from_save_json("{\"version\": 1, \"version\": 1}"),
            Err(SaveError::Json(_))
        ));
        assert!(matches!(
            Game::from_save_json("{\"version\": 1, \"elapsed\": 1e999}"),
            Err(SaveError::Json(_))
        ));
    }

    #[test]
    fn save_load_cyrillic_path_and_restart_after_load() {
        let path = std::env::temp_dir()
            .join("opencode")
            .join("iso_rpg-лунный-кристалл-сохранение.json");
        let _ = fs::remove_file(&path);
        let mut game = started_game();
        talk_to_elder_accept(&mut game);
        walk_to(&mut game, [7.5, 0.0, 4.5]);
        game.interact().expect("open gate");
        game.step(1.0 / 60.0, MoveInput::new(1.0, 1.0))
            .expect("step");
        game.save_to_path(&path).expect("save to cyrillic path");
        assert!(path.is_file());

        let loaded = Game::load_from_path(&path).expect("load cyrillic path");
        assert_eq!(loaded.phase(), Phase::Playing);
        assert_eq!(loaded.inventory_count("key"), 1);
        assert!(loaded.is_door_open());
        assert_eq!(loaded.quest_stage(), 1);
        assert_same_playing_state(&game, &loaded);

        // Transactional restore into another game, then full restart.
        let mut target = started_game();
        target.restore_from_path(&path).expect("restore path");
        assert_eq!(target.inventory_count("key"), 1);
        assert!(target.is_door_open());
        target.restart().expect("restart");
        assert_eq!(target.phase(), Phase::Menu);
        assert_eq!(target.quest_stage(), 0);
        assert_eq!(target.inventory_count("key"), 0);
        assert!(!target.is_door_open());
        assert!(target.is_crystal_available());
        assert_eq!(target.player_position(), tile_center(PLAYER_START_TILE));
        let _ = fs::remove_file(&path);
    }
}
