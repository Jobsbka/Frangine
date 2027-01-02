//! Deterministic story/scenario runtime core for [`ScenarioDocument`](crate::scenario::ScenarioDocument).
//!
//! This module owns mutable story progression: the current chapter/scene/objective, typed
//! scenario variables, objective statuses, an item inventory, an active dialogue session
//! backed by [`DialogueSession`], and a bounded event journal. It deliberately contains no
//! renderer, audio, or file-system side effects. Runtime state can be saved and restored as a
//! canonical OGON document (`3tone.story.runtime_state`, schema 1).
//!
//! # Invariants
//!
//! - The scenario document is validated at construction; all authored conditions and effects
//!   must reference declared scenario variables with matching kinds (`bool` for dialogue flags,
//!   `int` for dialogue variables; items are untyped inventory entries).
//! - Every fallible mutating operation is transactional: on error, neither variables, items,
//!   objective statuses, the current scene/objective, the active dialogue session, nor the
//!   event journal changes.
//! - An active dialogue temporarily owns the boolean/integer variables and item inventory.
//!   Scene transitions, variable updates, and objective status changes are rejected while a
//!   dialogue is active ([`ScenarioRuntimeError::DialogueActive`]).
//! - An active dialogue stores its pre-entry [`DialogueState`] and the exact deterministic
//!   action sequence. Loading replays that sequence through [`DialogueSession`] and verifies
//!   the resulting state and current page, so a corrupted save cannot desynchronise the story.
//! - All maps are `BTreeMap`s and all lists use authored/deterministic order. The event journal
//!   is bounded to [`MAX_RUNTIME_EVENT_LOG`] entries (oldest entries are dropped first).
//! - OGON parsing is strict: unknown metadata keys, unknown node attributes, unknown fields,
//!   wrong value types, duplicate entries, dangling references, and exceeded limits are
//!   rejected with typed errors. JSON input is rejected explicitly.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::dialogue::{
    DialogueCondition, DialogueEffect, DialogueError, DialogueOutcome, DialogueSession,
    DialogueState, DialogueStep, DialogueView, MAX_DIALOGUE_CONDITION_DEPTH, MAX_DIALOGUE_FLAGS,
    MAX_DIALOGUE_NAME_CHARS, MAX_DIALOGUE_VARIABLES,
};
use crate::ogon::{OgonDocument, OgonError, OgonGraph, OgonMetadata, OgonNode, OgonValue};
use crate::scenario::{
    ScenarioDocument, ScenarioError, ScenarioValue, ScenarioVariableKind, MAX_SCENARIO_TEXT_CHARS,
};

/// Canonical OGON format id for story runtime saves.
pub const STORY_RUNTIME_OGON_FORMAT: &str = "3tone.story.runtime_state";
/// Runtime save schema version.
pub const STORY_RUNTIME_SCHEMA_VERSION: u32 = 1;
/// Metadata key storing the runtime format id.
pub const STORY_RUNTIME_OGON_FORMAT_META_KEY: &str = "format";
/// Metadata key storing the runtime schema version.
pub const STORY_RUNTIME_OGON_SCHEMA_META_KEY: &str = "schema";

/// Fixed node id used for the root runtime OGON node.
const RUNTIME_OGON_ROOT_ID: &str = "runtime";

/// Maximum number of scenario variables tracked by the runtime.
pub const MAX_RUNTIME_VARIABLES: usize = 4096;
/// Maximum number of distinct item entries in the runtime inventory.
pub const MAX_RUNTIME_ITEMS: usize = 4096;
/// Maximum number of stored non-pending objective status entries.
pub const MAX_RUNTIME_OBJECTIVE_STATUSES: usize = 16_384;
/// Maximum number of entries retained in the event journal.
pub const MAX_RUNTIME_EVENT_LOG: usize = 1024;
/// Maximum number of replayable actions in one active dialogue session.
pub const MAX_RUNTIME_DIALOGUE_ACTIONS: usize = 16_384;

/// Largest integer that round-trips exactly through the shared `f64` JSON number layer.
const MAX_SAFE_JSON_INTEGER: i64 = 9_007_199_254_740_991;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

type ObjectiveStatusMap = BTreeMap<(String, String), ObjectiveStatus>;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors produced by story runtime construction, actions, and OGON persistence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ScenarioRuntimeError {
    /// The base scenario document failed validation.
    InvalidDocument(ScenarioError),
    /// A dialogue session/condition/graph operation failed.
    Dialogue(DialogueError),
    /// The OGON parser or serializer failed.
    Ogon(OgonError),
    /// The runtime save schema version is not [`STORY_RUNTIME_SCHEMA_VERSION`].
    UnsupportedVersion(u32),
    /// OGON metadata is missing, malformed, or contains unknown keys.
    InvalidOgonMetadata(String),
    /// OGON document structure or values are invalid for a runtime save.
    InvalidOgonStructure(String),
    /// A name/id is empty, too long, or contains disallowed control characters.
    InvalidName(String),
    /// A text value is empty, too long, or contains NUL.
    InvalidText(String),
    /// A configured collection/array limit was exceeded.
    LimitExceeded {
        /// What exceeded the limit.
        context: String,
        /// Observed value.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A referenced scene does not exist.
    UnknownScene(String),
    /// A referenced objective does not exist in the given scene.
    UnknownObjective {
        /// Scene id.
        scene: String,
        /// Objective id.
        objective: String,
    },
    /// A referenced dialogue does not exist in the given scene.
    UnknownDialogue {
        /// Scene id.
        scene: String,
        /// Dialogue id.
        dialogue: String,
    },
    /// A variable name is not declared by the scenario document.
    UnknownVariable(String),
    /// A variable value/effect kind does not match the declared variable kind.
    VariableKindMismatch {
        /// Variable name.
        name: String,
        /// Expected kind name.
        expected: String,
        /// Actual kind name.
        actual: String,
    },
    /// The scenario does not define or reference a required start scene.
    MissingStartScene,
    /// A scene transition is not listed in the current scene's `next_scenes`.
    UnknownTransition {
        /// Current scene id.
        scene: String,
        /// Requested target scene id.
        target: String,
    },
    /// The current scene has no outgoing `next_scenes` transition.
    NoNextScene(String),
    /// An integer is outside the exact JSON-safe range (±2^53 - 1).
    IntegerOutOfSafeRange {
        /// Value context.
        context: String,
        /// Rejected value.
        value: i64,
    },
    /// Checked arithmetic overflowed.
    ArithmeticOverflow(String),
    /// There are not enough items to take the requested count.
    InsufficientItems {
        /// Item name.
        name: String,
        /// Available count.
        available: u32,
        /// Requested count.
        required: u32,
    },
    /// The operation requires a dialogue to be active.
    NoActiveDialogue,
    /// A dialogue is already active.
    DialogueAlreadyActive,
    /// The operation is not allowed while a dialogue is active.
    DialogueActive,
    /// The objective is already completed.
    ObjectiveAlreadyCompleted {
        /// Scene id.
        scene: String,
        /// Objective id.
        objective: String,
    },
    /// The objective has failed and cannot be completed.
    ObjectiveFailed {
        /// Scene id.
        scene: String,
        /// Objective id.
        objective: String,
    },
    /// The objective condition does not hold in the current runtime state.
    ObjectiveUnavailable {
        /// Scene id.
        scene: String,
        /// Objective id.
        objective: String,
    },
    /// The saved runtime belongs to a different scenario document.
    IncompatibleScenario {
        /// Fingerprint expected for the supplied scenario.
        expected: String,
        /// Fingerprint stored in the save.
        found: String,
    },
    /// Stored runtime state is internally inconsistent or cannot be replayed.
    InvalidState(String),
}

impl fmt::Display for ScenarioRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDocument(error) => {
                write!(f, "недопустимый документ сценария: {error}")
            }
            Self::Dialogue(error) => write!(f, "ошибка диалога рантайма: {error}"),
            Self::Ogon(error) => write!(f, "ошибка OGON рантайма: {error}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "неподдерживаемая версия схемы рантайма {version}")
            }
            Self::InvalidOgonMetadata(message) => {
                write!(f, "недопустимые метаданные OGON рантайма: {message}")
            }
            Self::InvalidOgonStructure(message) => {
                write!(f, "недопустимая структура OGON рантайма: {message}")
            }
            Self::InvalidName(message) => {
                write!(f, "недопустимое имя рантайма: {message}")
            }
            Self::InvalidText(message) => write!(f, "недопустимый текст рантайма: {message}"),
            Self::LimitExceeded {
                context,
                count,
                limit,
            } => write!(f, "превышен лимит {context}: {count} > {limit}"),
            Self::UnknownScene(scene) => write!(f, "неизвестная сцена сценария {scene:?}"),
            Self::UnknownObjective { scene, objective } => write!(
                f,
                "неизвестная цель {objective:?} в сцене сценария {scene:?}"
            ),
            Self::UnknownDialogue { scene, dialogue } => write!(
                f,
                "неизвестный диалог {dialogue:?} в сцене сценария {scene:?}"
            ),
            Self::UnknownVariable(name) => {
                write!(f, "неизвестная переменная сценария {name:?}")
            }
            Self::VariableKindMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "несоответствие типа переменной {name:?}: ожидается {expected}, получено {actual}"
            ),
            Self::MissingStartScene => f.write_str("сценарий не задаёт стартовую сцену"),
            Self::UnknownTransition { scene, target } => write!(
                f,
                "переход из сцены {scene:?} в {target:?} не предусмотрен next_scenes"
            ),
            Self::NoNextScene(scene) => {
                write!(f, "у сцены {scene:?} нет следующей сцены")
            }
            Self::IntegerOutOfSafeRange { context, value } => write!(
                f,
                "целое значение вне точного безопасного диапазона JSON для {context}: {value}"
            ),
            Self::ArithmeticOverflow(context) => {
                write!(f, "арифметическое переполнение рантайма: {context}")
            }
            Self::InsufficientItems {
                name,
                available,
                required,
            } => write!(
                f,
                "недостаточно предметов {name:?}: есть {available}, нужно {required}"
            ),
            Self::NoActiveDialogue => f.write_str("нет активного диалога"),
            Self::DialogueAlreadyActive => f.write_str("диалог уже активен"),
            Self::DialogueActive => f.write_str("действие запрещено во время активного диалога"),
            Self::ObjectiveAlreadyCompleted { scene, objective } => write!(
                f,
                "цель {objective:?} в сцене {scene:?} уже завершена"
            ),
            Self::ObjectiveFailed { scene, objective } => {
                write!(f, "цель {objective:?} в сцене {scene:?} провалена")
            }
            Self::ObjectiveUnavailable { scene, objective } => write!(
                f,
                "цель {objective:?} в сцене {scene:?} недоступна по условию"
            ),
            Self::IncompatibleScenario { expected, found } => write!(
                f,
                "сохранение рантайма относится к другому сценарию: ожидается {expected}, найдено {found}"
            ),
            Self::InvalidState(message) => {
                write!(f, "недопустимое состояние рантайма: {message}")
            }
        }
    }
}

impl std::error::Error for ScenarioRuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidDocument(error) => Some(error),
            Self::Dialogue(error) => Some(error),
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ScenarioError> for ScenarioRuntimeError {
    fn from(error: ScenarioError) -> Self {
        Self::InvalidDocument(error)
    }
}

impl From<DialogueError> for ScenarioRuntimeError {
    fn from(error: DialogueError) -> Self {
        Self::Dialogue(error)
    }
}

impl From<OgonError> for ScenarioRuntimeError {
    fn from(error: OgonError) -> Self {
        Self::Ogon(error)
    }
}

// ---------------------------------------------------------------------------
// Public value types
// ---------------------------------------------------------------------------

/// Lifecycle status of a scene objective.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObjectiveStatus {
    /// Objective is known but not active yet.
    Pending,
    /// Objective is currently active.
    Active,
    /// Objective has been completed; its effects were applied once.
    Completed,
    /// Objective has failed and cannot be completed.
    Failed,
}

impl ObjectiveStatus {
    /// Canonical lowercase spelling used in OGON saves.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Active => "active",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text {
            "pending" => Some(Self::Pending),
            "active" => Some(Self::Active),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// Category of a bounded runtime journal entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RuntimeEventKind {
    /// The runtime entered a scene (`advance_scene*`).
    SceneEntered,
    /// An objective was completed.
    ObjectiveCompleted,
    /// A dialogue session started.
    DialogueStarted,
    /// A dialogue session ended.
    DialogueEnded,
    /// An authored `emit_event` effect fired from dialogue or an objective.
    EmittedEvent,
    /// An external game event submitted through [`StoryRuntime::apply_event`].
    ExternalEvent,
}

impl RuntimeEventKind {
    /// Canonical lowercase spelling used in OGON saves.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SceneEntered => "scene_entered",
            Self::ObjectiveCompleted => "objective_completed",
            Self::DialogueStarted => "dialogue_started",
            Self::DialogueEnded => "dialogue_ended",
            Self::EmittedEvent => "emitted_event",
            Self::ExternalEvent => "external_event",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text {
            "scene_entered" => Some(Self::SceneEntered),
            "objective_completed" => Some(Self::ObjectiveCompleted),
            "dialogue_started" => Some(Self::DialogueStarted),
            "dialogue_ended" => Some(Self::DialogueEnded),
            "emitted_event" => Some(Self::EmittedEvent),
            "external_event" => Some(Self::ExternalEvent),
            _ => None,
        }
    }
}

/// One bounded journal entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RuntimeLogEntry {
    /// Entry category.
    pub kind: RuntimeEventKind,
    /// Scene/objective/dialogue id or event name.
    pub name: String,
}

/// Initial objective status override accepted by [`StoryRuntime::new`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RuntimeObjectiveState {
    /// Scene id.
    pub scene: String,
    /// Objective id.
    pub objective: String,
    /// Desired status.
    pub status: ObjectiveStatus,
}

/// Initial runtime state accepted by [`StoryRuntime::new`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RuntimeInitialState {
    /// Start scene override; defaults to the scenario `start_scene`.
    pub scene: Option<String>,
    /// Initial current objective override inside the start scene.
    pub current_objective: Option<String>,
    /// Variable value overrides; names must be declared and kinds must match.
    pub variables: BTreeMap<String, ScenarioValue>,
    /// Objective status overrides checked against the scenario document.
    pub objective_statuses: Vec<RuntimeObjectiveState>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum DialogueAction {
    Advance,
    Choose(usize),
}

#[derive(Clone, Debug)]
struct ActiveDialogue {
    scene: String,
    dialogue_id: String,
    session: DialogueSession,
    start_state: DialogueState,
    actions: Vec<DialogueAction>,
}

/// Deterministic story runtime over an owned, validated [`ScenarioDocument`].
#[derive(Clone, Debug)]
pub struct StoryRuntime {
    scenario: ScenarioDocument,
    fingerprint: String,
    current_scene: String,
    current_chapter: String,
    current_objective: Option<String>,
    variables: BTreeMap<String, ScenarioValue>,
    items: BTreeMap<String, u32>,
    objective_statuses: BTreeMap<(String, String), ObjectiveStatus>,
    active_dialogue: Option<ActiveDialogue>,
    log: Vec<RuntimeLogEntry>,
}

// ---------------------------------------------------------------------------
// Public runtime API
// ---------------------------------------------------------------------------

impl StoryRuntime {
    /// Validate `scenario` and create a runtime at the requested initial state.
    ///
    /// The document is cloned; later mutation of the caller's document does not affect the
    /// runtime. Errors are transactional: no partially initialized runtime is returned.
    pub fn new(
        scenario: &ScenarioDocument,
        initial: RuntimeInitialState,
    ) -> Result<Self, ScenarioRuntimeError> {
        scenario.validate()?;
        validate_document_bindings(scenario)?;
        let fingerprint = scenario_fingerprint(scenario)?;

        let current_scene = match initial.scene.as_deref() {
            Some(scene) => scene.to_owned(),
            None => scenario
                .start_scene
                .clone()
                .ok_or(ScenarioRuntimeError::MissingStartScene)?,
        };
        if scenario.scene(&current_scene).is_none() {
            return Err(ScenarioRuntimeError::UnknownScene(current_scene));
        }
        let current_chapter = chapter_for_scene(scenario, &current_scene)?;
        let variables = build_initial_variables(scenario, &initial.variables)?;
        let (objective_statuses, current_objective) =
            build_initial_objectives(scenario, &current_scene, &initial)?;

        Ok(Self {
            scenario: scenario.clone(),
            fingerprint,
            current_scene,
            current_chapter,
            current_objective,
            variables,
            items: BTreeMap::new(),
            objective_statuses,
            active_dialogue: None,
            log: Vec::new(),
        })
    }

    /// Borrow the owned scenario document.
    #[must_use]
    pub fn scenario(&self) -> &ScenarioDocument {
        &self.scenario
    }

    /// Current scene id.
    #[must_use]
    pub fn current_scene(&self) -> &str {
        &self.current_scene
    }

    /// Current chapter id.
    #[must_use]
    pub fn current_chapter(&self) -> &str {
        &self.current_chapter
    }

    /// Current objective id in the current scene, if any.
    #[must_use]
    pub fn current_objective(&self) -> Option<&str> {
        self.current_objective.as_deref()
    }

    /// Active dialogue `(scene_id, dialogue_id)`, if any.
    #[must_use]
    pub fn active_dialogue(&self) -> Option<(&str, &str)> {
        self.active_dialogue
            .as_ref()
            .map(|active| (active.scene.as_str(), active.dialogue_id.as_str()))
    }

    /// Active dialogue id, if any.
    #[must_use]
    pub fn current_dialogue_id(&self) -> Option<&str> {
        self.active_dialogue
            .as_ref()
            .map(|active| active.dialogue_id.as_str())
    }

    /// Cached view of the active dialogue, if any.
    #[must_use]
    pub fn dialogue_view(&self) -> Option<&DialogueView> {
        self.active_dialogue
            .as_ref()
            .and_then(|active| active.session.view())
    }

    /// Borrow all scenario variable values (declared order via `BTreeMap`).
    #[must_use]
    pub fn variables(&self) -> &BTreeMap<String, ScenarioValue> {
        &self.variables
    }

    /// Borrow the item inventory (positive counts only).
    #[must_use]
    pub fn items(&self) -> &BTreeMap<String, u32> {
        &self.items
    }

    /// Return an item count, or `0` when absent.
    #[must_use]
    pub fn item_count(&self, name: &str) -> u32 {
        self.items.get(name).copied().unwrap_or(0)
    }

    /// Borrow the bounded event journal.
    #[must_use]
    pub fn log(&self) -> &[RuntimeLogEntry] {
        &self.log
    }

    /// Outgoing `next_scenes` of the current scene in authored order.
    #[must_use]
    pub fn next_scenes(&self) -> &[String] {
        self.scenario
            .scene(&self.current_scene)
            .map_or(&[], |scene| scene.next_scenes.as_slice())
    }

    /// Whether the story is at a terminal scene with no active dialogue.
    #[must_use]
    pub fn is_at_end(&self) -> bool {
        self.active_dialogue.is_none() && self.next_scenes().is_empty()
    }

    /// Return a variable value; fails with [`ScenarioRuntimeError::UnknownVariable`].
    pub fn get_variable(&self, name: &str) -> Result<&ScenarioValue, ScenarioRuntimeError> {
        self.variables
            .get(name)
            .ok_or_else(|| ScenarioRuntimeError::UnknownVariable(name.to_owned()))
    }

    /// Set a declared variable after kind and value validation.
    ///
    /// Disallowed while a dialogue is active.
    pub fn set_variable(
        &mut self,
        name: &str,
        value: ScenarioValue,
    ) -> Result<(), ScenarioRuntimeError> {
        self.ensure_no_active_dialogue()?;
        let declaration = self
            .scenario
            .variable(name)
            .ok_or_else(|| ScenarioRuntimeError::UnknownVariable(name.to_owned()))?;
        validate_value(declaration.kind, &value, name)?;
        self.variables.insert(name.to_owned(), value);
        Ok(())
    }

    /// Evaluate a dialogue condition against the current variables and items.
    pub fn evaluate_condition(
        &self,
        condition: &DialogueCondition,
    ) -> Result<bool, ScenarioRuntimeError> {
        validate_condition_bindings(&self.scenario, condition, 1)?;
        let state = build_dialogue_state(&self.variables, &self.items)?;
        condition
            .evaluate(&state)
            .map_err(ScenarioRuntimeError::Dialogue)
    }

    /// Whether `scene_id` is an authored next-scene transition from the current scene.
    pub fn scene_available(&self, scene_id: &str) -> Result<bool, ScenarioRuntimeError> {
        if self.scenario.scene(scene_id).is_none() {
            return Err(ScenarioRuntimeError::UnknownScene(scene_id.to_owned()));
        }
        let current = self
            .scenario
            .scene(&self.current_scene)
            .ok_or_else(|| ScenarioRuntimeError::UnknownScene(self.current_scene.clone()))?;
        Ok(current.next_scenes.iter().any(|next| next == scene_id))
    }

    /// Whether an objective exists, is not completed/failed, and its condition holds.
    pub fn objective_available(
        &self,
        scene_id: &str,
        objective_id: &str,
    ) -> Result<bool, ScenarioRuntimeError> {
        let objective = find_objective(&self.scenario, scene_id, objective_id)?;
        let status = self.objective_status(scene_id, objective_id)?;
        if matches!(status, ObjectiveStatus::Completed | ObjectiveStatus::Failed) {
            return Ok(false);
        }
        match &objective.condition {
            Some(condition) => self.evaluate_condition(condition),
            None => Ok(true),
        }
    }

    /// Objective status in a scene; missing entries default to [`ObjectiveStatus::Pending`].
    pub fn objective_status(
        &self,
        scene_id: &str,
        objective_id: &str,
    ) -> Result<ObjectiveStatus, ScenarioRuntimeError> {
        let _ = find_objective(&self.scenario, scene_id, objective_id)?;
        Ok(self
            .objective_statuses
            .get(&(scene_id.to_owned(), objective_id.to_owned()))
            .copied()
            .unwrap_or(ObjectiveStatus::Pending))
    }

    /// Move to the first authored `next_scenes` target of the current scene.
    ///
    /// Disallowed while a dialogue is active.
    pub fn advance_scene(&mut self) -> Result<(), ScenarioRuntimeError> {
        self.ensure_no_active_dialogue()?;
        let target = self
            .next_scenes()
            .first()
            .cloned()
            .ok_or_else(|| ScenarioRuntimeError::NoNextScene(self.current_scene.clone()))?;
        self.enter_scene(&target)
    }

    /// Move to an explicit `next_scenes` target of the current scene.
    ///
    /// Disallowed while a dialogue is active.
    pub fn advance_scene_to(&mut self, target: &str) -> Result<(), ScenarioRuntimeError> {
        self.ensure_no_active_dialogue()?;
        let available = self.next_scenes().iter().any(|next| next == target);
        if !available {
            return Err(ScenarioRuntimeError::UnknownTransition {
                scene: self.current_scene.clone(),
                target: target.to_owned(),
            });
        }
        self.enter_scene(target)
    }

    /// Complete an objective of the current scene and apply its effects exactly once.
    ///
    /// Disallowed while a dialogue is active.
    pub fn complete_objective(&mut self, objective_id: &str) -> Result<(), ScenarioRuntimeError> {
        self.ensure_no_active_dialogue()?;
        self.complete_objective_in_scene(&self.current_scene.clone(), objective_id)
    }

    /// Set an objective status explicitly.
    ///
    /// Setting [`ObjectiveStatus::Completed`] behaves like [`Self::complete_objective`]
    /// (condition and effects are enforced). Completed statuses are terminal. Disallowed while
    /// a dialogue is active.
    pub fn set_objective_status(
        &mut self,
        scene_id: &str,
        objective_id: &str,
        status: ObjectiveStatus,
    ) -> Result<(), ScenarioRuntimeError> {
        self.ensure_no_active_dialogue()?;
        let _ = find_objective(&self.scenario, scene_id, objective_id)?;
        let key = (scene_id.to_owned(), objective_id.to_owned());
        let current = self
            .objective_statuses
            .get(&key)
            .copied()
            .unwrap_or(ObjectiveStatus::Pending);
        if current == ObjectiveStatus::Completed {
            return Err(ScenarioRuntimeError::ObjectiveAlreadyCompleted {
                scene: scene_id.to_owned(),
                objective: objective_id.to_owned(),
            });
        }
        if status == ObjectiveStatus::Completed {
            return self.complete_objective_in_scene(scene_id, objective_id);
        }

        let mut statuses = self.objective_statuses.clone();
        apply_status_entry(&mut statuses, &key, status)?;
        let mut current_objective = self.current_objective.clone();
        if scene_id == self.current_scene {
            if status == ObjectiveStatus::Active {
                current_objective = Some(objective_id.to_owned());
            } else if current_objective.as_deref() == Some(objective_id) {
                current_objective = select_current_objective(
                    &self.scenario,
                    &self.current_scene,
                    &mut statuses,
                    Some(objective_id),
                )?;
            }
        }
        self.objective_statuses = statuses;
        self.current_objective = current_objective;
        Ok(())
    }

    /// Append an external game event to the bounded journal.
    pub fn apply_event(&mut self, name: &str) -> Result<(), ScenarioRuntimeError> {
        validate_name_like(name)?;
        push_log(
            &mut self.log,
            RuntimeEventKind::ExternalEvent,
            name.to_owned(),
        );
        Ok(())
    }

    /// Start a dialogue from the current scene.
    ///
    /// The dialogue's start-node `on_enter` effects run transactionally. Disallowed when a
    /// dialogue is already active.
    pub fn start_dialogue(&mut self, dialogue_id: &str) -> Result<(), ScenarioRuntimeError> {
        if self.active_dialogue.is_some() {
            return Err(ScenarioRuntimeError::DialogueAlreadyActive);
        }
        let scene = self
            .scenario
            .scene(&self.current_scene)
            .ok_or_else(|| ScenarioRuntimeError::UnknownScene(self.current_scene.clone()))?;
        let graph = scene
            .dialogues
            .iter()
            .find(|dialogue| dialogue.id == dialogue_id)
            .map(|dialogue| dialogue.graph.clone())
            .ok_or_else(|| ScenarioRuntimeError::UnknownDialogue {
                scene: self.current_scene.clone(),
                dialogue: dialogue_id.to_owned(),
            })?;

        let start_state = build_dialogue_state(&self.variables, &self.items)?;
        let (session, initial_events) = DialogueSession::new(graph, start_state.clone())
            .map_err(ScenarioRuntimeError::Dialogue)?;
        let mut variables = self.variables.clone();
        let mut items = self.items.clone();
        sync_from_dialogue_state(&self.scenario, &mut variables, &mut items, session.state())?;

        let active = ActiveDialogue {
            scene: self.current_scene.clone(),
            dialogue_id: dialogue_id.to_owned(),
            session,
            start_state,
            actions: Vec::new(),
        };
        let mut log = self.log.clone();
        push_log(
            &mut log,
            RuntimeEventKind::DialogueStarted,
            dialogue_id.to_owned(),
        );
        for event in initial_events {
            push_log(&mut log, RuntimeEventKind::EmittedEvent, event.name);
        }
        self.variables = variables;
        self.items = items;
        self.active_dialogue = Some(active);
        self.log = log;
        Ok(())
    }

    /// Advance the active dialogue by one page or follow a linear `next`.
    ///
    /// Returns the same [`DialogueStep`] as [`DialogueSession::advance_page`]. Ending the
    /// dialogue removes the active session. Errors leave all runtime state unchanged.
    pub fn advance_page(&mut self) -> Result<DialogueStep, ScenarioRuntimeError> {
        self.perform_dialogue_action(DialogueAction::Advance)
    }

    /// Select an available choice on the last page of the active dialogue.
    ///
    /// Returns the same [`DialogueStep`] as [`DialogueSession::select_choice`]. Ending the
    /// dialogue removes the active session. Errors leave all runtime state unchanged.
    pub fn choose(&mut self, index: usize) -> Result<DialogueStep, ScenarioRuntimeError> {
        self.perform_dialogue_action(DialogueAction::Choose(index))
    }

    fn ensure_no_active_dialogue(&self) -> Result<(), ScenarioRuntimeError> {
        if self.active_dialogue.is_some() {
            Err(ScenarioRuntimeError::DialogueActive)
        } else {
            Ok(())
        }
    }

    fn enter_scene(&mut self, target: &str) -> Result<(), ScenarioRuntimeError> {
        let chapter = chapter_for_scene(&self.scenario, target)?;
        let mut statuses = self.objective_statuses.clone();
        let current_objective =
            select_current_objective(&self.scenario, target, &mut statuses, None)?;
        target.clone_into(&mut self.current_scene);
        self.current_chapter = chapter;
        self.current_objective = current_objective;
        self.objective_statuses = statuses;
        push_log(
            &mut self.log,
            RuntimeEventKind::SceneEntered,
            target.to_owned(),
        );
        Ok(())
    }

    fn complete_objective_in_scene(
        &mut self,
        scene_id: &str,
        objective_id: &str,
    ) -> Result<(), ScenarioRuntimeError> {
        let mut variables = self.variables.clone();
        let mut items = self.items.clone();
        let mut statuses = self.objective_statuses.clone();
        let mut emitted = Vec::new();
        complete_objective_tx(
            &self.scenario,
            scene_id,
            objective_id,
            &mut variables,
            &mut items,
            &mut statuses,
            &mut emitted,
        )?;
        let mut current_objective = self.current_objective.clone();
        if scene_id == self.current_scene {
            current_objective =
                select_current_objective(&self.scenario, &self.current_scene, &mut statuses, None)?;
        }
        self.variables = variables;
        self.items = items;
        self.objective_statuses = statuses;
        self.current_objective = current_objective;
        push_log(
            &mut self.log,
            RuntimeEventKind::ObjectiveCompleted,
            objective_id.to_owned(),
        );
        for name in emitted {
            push_log(&mut self.log, RuntimeEventKind::EmittedEvent, name);
        }
        Ok(())
    }

    fn perform_dialogue_action(
        &mut self,
        action: DialogueAction,
    ) -> Result<DialogueStep, ScenarioRuntimeError> {
        let mut active = self
            .active_dialogue
            .clone()
            .ok_or(ScenarioRuntimeError::NoActiveDialogue)?;
        let before_view = active.session.view().cloned();
        let step = match action {
            DialogueAction::Advance => active.session.advance_page(),
            DialogueAction::Choose(index) => active.session.select_choice(index),
        }
        .map_err(ScenarioRuntimeError::Dialogue)?;

        // Advancing on the last page of a choice node is a defined no-op, but advancing to the
        // last page of a multi-page choice node also reports `WaitingForChoice`.
        if action == DialogueAction::Advance && step.outcome == DialogueOutcome::WaitingForChoice {
            let unchanged = match (&before_view, active.session.view()) {
                (Some(before), Some(after)) => {
                    before.node_id == after.node_id && before.page_index == after.page_index
                }
                _ => false,
            };
            if unchanged {
                return Ok(step);
            }
        }

        let mut variables = self.variables.clone();
        let mut items = self.items.clone();
        sync_from_dialogue_state(
            &self.scenario,
            &mut variables,
            &mut items,
            active.session.state(),
        )?;

        let ended = matches!(step.outcome, DialogueOutcome::Ended { .. });
        let mut log = self.log.clone();
        for event in &step.events {
            push_log(&mut log, RuntimeEventKind::EmittedEvent, event.name.clone());
        }
        if ended {
            push_log(
                &mut log,
                RuntimeEventKind::DialogueEnded,
                active.dialogue_id.clone(),
            );
            self.active_dialogue = None;
        } else {
            if active.actions.len() >= MAX_RUNTIME_DIALOGUE_ACTIONS {
                return Err(ScenarioRuntimeError::LimitExceeded {
                    context: "количество действий активного диалога".to_owned(),
                    count: active.actions.len().saturating_add(1),
                    limit: MAX_RUNTIME_DIALOGUE_ACTIONS,
                });
            }
            active.actions.push(action);
            self.active_dialogue = Some(active);
        }
        self.variables = variables;
        self.items = items;
        self.log = log;
        Ok(step)
    }
}

// ---------------------------------------------------------------------------
// Validation and state helpers
// ---------------------------------------------------------------------------

fn chapter_for_scene(
    scenario: &ScenarioDocument,
    scene_id: &str,
) -> Result<String, ScenarioRuntimeError> {
    for chapter in &scenario.chapters {
        if chapter.scenes.iter().any(|id| id == scene_id) {
            return Ok(chapter.id.clone());
        }
    }
    Err(ScenarioRuntimeError::UnknownScene(scene_id.to_owned()))
}

fn find_objective<'a>(
    scenario: &'a ScenarioDocument,
    scene_id: &str,
    objective_id: &str,
) -> Result<&'a crate::scenario::ScenarioObjective, ScenarioRuntimeError> {
    let scene = scenario
        .scene(scene_id)
        .ok_or_else(|| ScenarioRuntimeError::UnknownScene(scene_id.to_owned()))?;
    scene
        .objectives
        .iter()
        .find(|objective| objective.id == objective_id)
        .ok_or_else(|| ScenarioRuntimeError::UnknownObjective {
            scene: scene_id.to_owned(),
            objective: objective_id.to_owned(),
        })
}

fn variable_kind_name(kind: ScenarioVariableKind) -> &'static str {
    match kind {
        ScenarioVariableKind::Bool => "bool",
        ScenarioVariableKind::Int => "int",
        ScenarioVariableKind::Text => "text",
    }
}

fn value_kind_name(value: &ScenarioValue) -> &'static str {
    match value {
        ScenarioValue::Bool(_) => "bool",
        ScenarioValue::Int(_) => "int",
        ScenarioValue::Text(_) => "text",
    }
}

fn kind_mismatch(name: &str, expected: ScenarioVariableKind, actual: &str) -> ScenarioRuntimeError {
    ScenarioRuntimeError::VariableKindMismatch {
        name: name.to_owned(),
        expected: variable_kind_name(expected).to_owned(),
        actual: actual.to_owned(),
    }
}

fn validate_safe_integer(value: i64, context: &str) -> Result<(), ScenarioRuntimeError> {
    if (-MAX_SAFE_JSON_INTEGER..=MAX_SAFE_JSON_INTEGER).contains(&value) {
        Ok(())
    } else {
        Err(ScenarioRuntimeError::IntegerOutOfSafeRange {
            context: context.to_owned(),
            value,
        })
    }
}

fn validate_value(
    kind: ScenarioVariableKind,
    value: &ScenarioValue,
    context: &str,
) -> Result<(), ScenarioRuntimeError> {
    match (kind, value) {
        (ScenarioVariableKind::Bool, ScenarioValue::Bool(_)) => Ok(()),
        (ScenarioVariableKind::Int, ScenarioValue::Int(value)) => {
            validate_safe_integer(*value, context)
        }
        (ScenarioVariableKind::Text, ScenarioValue::Text(value)) => {
            if value.is_empty() {
                return Err(ScenarioRuntimeError::InvalidText(format!(
                    "{context}: пустое текстовое значение"
                )));
            }
            if value.contains('\0') {
                return Err(ScenarioRuntimeError::InvalidText(format!(
                    "{context}: содержит NUL"
                )));
            }
            let count = value.chars().count();
            if count > MAX_SCENARIO_TEXT_CHARS {
                return Err(ScenarioRuntimeError::InvalidText(format!(
                    "{context}: длина {count} превышает максимум {MAX_SCENARIO_TEXT_CHARS}"
                )));
            }
            Ok(())
        }
        (kind, value) => Err(kind_mismatch(context, kind, value_kind_name(value))),
    }
}

fn validate_name_like(name: &str) -> Result<(), ScenarioRuntimeError> {
    if name.is_empty() {
        return Err(ScenarioRuntimeError::InvalidName("пустое имя".to_owned()));
    }
    let count = name.chars().count();
    if count > MAX_DIALOGUE_NAME_CHARS {
        return Err(ScenarioRuntimeError::InvalidName(format!(
            "имя содержит {count} символов, максимум {MAX_DIALOGUE_NAME_CHARS}"
        )));
    }
    if name.chars().any(char::is_control) {
        return Err(ScenarioRuntimeError::InvalidName(
            "имя содержит управляющие символы".to_owned(),
        ));
    }
    Ok(())
}

fn check_declared_kind(
    scenario: &ScenarioDocument,
    name: &str,
    expected: ScenarioVariableKind,
) -> Result<(), ScenarioRuntimeError> {
    let declaration = scenario
        .variable(name)
        .ok_or_else(|| ScenarioRuntimeError::UnknownVariable(name.to_owned()))?;
    if declaration.kind == expected {
        Ok(())
    } else {
        Err(kind_mismatch(
            name,
            expected,
            variable_kind_name(declaration.kind),
        ))
    }
}

fn validate_condition_bindings(
    scenario: &ScenarioDocument,
    condition: &DialogueCondition,
    depth: usize,
) -> Result<(), ScenarioRuntimeError> {
    if depth > MAX_DIALOGUE_CONDITION_DEPTH {
        return Err(ScenarioRuntimeError::Dialogue(
            DialogueError::ConditionTooDeep {
                depth,
                limit: MAX_DIALOGUE_CONDITION_DEPTH,
            },
        ));
    }
    match condition {
        DialogueCondition::Flag { name, .. } => {
            check_declared_kind(scenario, name, ScenarioVariableKind::Bool)
        }
        DialogueCondition::Not(inner) => validate_condition_bindings(scenario, inner, depth + 1),
        DialogueCondition::All(items) | DialogueCondition::Any(items) => {
            for item in items {
                validate_condition_bindings(scenario, item, depth + 1)?;
            }
            Ok(())
        }
        DialogueCondition::VarCompare { name, .. } => {
            check_declared_kind(scenario, name, ScenarioVariableKind::Int)
        }
        DialogueCondition::HasItem { name, .. } => validate_name_like(name),
    }
}

fn validate_effect_bindings(
    scenario: &ScenarioDocument,
    effect: &DialogueEffect,
) -> Result<(), ScenarioRuntimeError> {
    match effect {
        DialogueEffect::SetFlag { name, .. } => {
            check_declared_kind(scenario, name, ScenarioVariableKind::Bool)
        }
        DialogueEffect::SetVar { name, .. } | DialogueEffect::AddVar { name, .. } => {
            check_declared_kind(scenario, name, ScenarioVariableKind::Int)
        }
        DialogueEffect::GiveItem { name, .. }
        | DialogueEffect::TakeItem { name, .. }
        | DialogueEffect::EmitEvent { name } => validate_name_like(name),
    }
}

fn validate_effects_bindings(
    scenario: &ScenarioDocument,
    effects: &[DialogueEffect],
) -> Result<(), ScenarioRuntimeError> {
    for effect in effects {
        validate_effect_bindings(scenario, effect)?;
    }
    Ok(())
}

fn validate_document_bindings(scenario: &ScenarioDocument) -> Result<(), ScenarioRuntimeError> {
    for scene in scenario.scenes.values() {
        for objective in &scene.objectives {
            if let Some(condition) = &objective.condition {
                validate_condition_bindings(scenario, condition, 1)?;
            }
            validate_effects_bindings(scenario, &objective.effects)?;
        }
        for dialogue in &scene.dialogues {
            for node in &dialogue.graph.nodes {
                validate_effects_bindings(scenario, &node.on_enter)?;
                for choice in &node.choices {
                    if let Some(condition) = &choice.condition {
                        validate_condition_bindings(scenario, condition, 1)?;
                    }
                    validate_effects_bindings(scenario, &choice.effects)?;
                }
            }
        }
    }
    Ok(())
}

fn build_initial_variables(
    scenario: &ScenarioDocument,
    overrides: &BTreeMap<String, ScenarioValue>,
) -> Result<BTreeMap<String, ScenarioValue>, ScenarioRuntimeError> {
    for name in overrides.keys() {
        if scenario.variable(name).is_none() {
            return Err(ScenarioRuntimeError::UnknownVariable(name.clone()));
        }
    }
    let mut variables = BTreeMap::new();
    for (name, declaration) in &scenario.variables {
        let value = match overrides.get(name) {
            Some(value) => {
                validate_value(declaration.kind, value, name)?;
                value.clone()
            }
            None => declaration.initial.clone(),
        };
        variables.insert(name.clone(), value);
    }
    if variables.len() > MAX_RUNTIME_VARIABLES {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "количество переменных рантайма".to_owned(),
            count: variables.len(),
            limit: MAX_RUNTIME_VARIABLES,
        });
    }
    Ok(variables)
}

fn build_initial_objectives(
    scenario: &ScenarioDocument,
    current_scene: &str,
    initial: &RuntimeInitialState,
) -> Result<(ObjectiveStatusMap, Option<String>), ScenarioRuntimeError> {
    if initial.objective_statuses.len() > MAX_RUNTIME_OBJECTIVE_STATUSES {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "количество статусов целей рантайма".to_owned(),
            count: initial.objective_statuses.len(),
            limit: MAX_RUNTIME_OBJECTIVE_STATUSES,
        });
    }
    let mut statuses = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for entry in &initial.objective_statuses {
        let _ = find_objective(scenario, &entry.scene, &entry.objective)?;
        let key = (entry.scene.clone(), entry.objective.clone());
        if !seen.insert(key.clone()) {
            return Err(ScenarioRuntimeError::InvalidState(format!(
                "повторяющийся статус цели {:?} сцены {:?}",
                entry.objective, entry.scene
            )));
        }
        apply_status_entry(&mut statuses, &key, entry.status)?;
    }
    let current_objective = match initial.current_objective.as_deref() {
        Some(objective_id) => {
            let objective = find_objective(scenario, current_scene, objective_id)?;
            let key = (current_scene.to_owned(), objective.id.clone());
            let status = statuses
                .get(&key)
                .copied()
                .unwrap_or(ObjectiveStatus::Pending);
            if status == ObjectiveStatus::Completed {
                return Err(ScenarioRuntimeError::ObjectiveAlreadyCompleted {
                    scene: current_scene.to_owned(),
                    objective: objective_id.to_owned(),
                });
            }
            if status == ObjectiveStatus::Failed {
                return Err(ScenarioRuntimeError::ObjectiveFailed {
                    scene: current_scene.to_owned(),
                    objective: objective_id.to_owned(),
                });
            }
            apply_status_entry(&mut statuses, &key, ObjectiveStatus::Active)?;
            Some(objective.id.clone())
        }
        None => select_current_objective(scenario, current_scene, &mut statuses, None)?,
    };
    Ok((statuses, current_objective))
}

fn apply_status_entry(
    statuses: &mut BTreeMap<(String, String), ObjectiveStatus>,
    key: &(String, String),
    status: ObjectiveStatus,
) -> Result<(), ScenarioRuntimeError> {
    if status == ObjectiveStatus::Pending {
        statuses.remove(key);
        return Ok(());
    }
    if !statuses.contains_key(key) && statuses.len() >= MAX_RUNTIME_OBJECTIVE_STATUSES {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "количество статусов целей рантайма".to_owned(),
            count: statuses.len().saturating_add(1),
            limit: MAX_RUNTIME_OBJECTIVE_STATUSES,
        });
    }
    statuses.insert(key.clone(), status);
    Ok(())
}

fn select_current_objective(
    scenario: &ScenarioDocument,
    scene_id: &str,
    statuses: &mut BTreeMap<(String, String), ObjectiveStatus>,
    exclude: Option<&str>,
) -> Result<Option<String>, ScenarioRuntimeError> {
    let scene = scenario
        .scene(scene_id)
        .ok_or_else(|| ScenarioRuntimeError::UnknownScene(scene_id.to_owned()))?;
    for objective in &scene.objectives {
        if exclude == Some(objective.id.as_str()) {
            continue;
        }
        let key = (scene_id.to_owned(), objective.id.clone());
        let status = statuses
            .get(&key)
            .copied()
            .unwrap_or(ObjectiveStatus::Pending);
        if matches!(status, ObjectiveStatus::Completed | ObjectiveStatus::Failed) {
            continue;
        }
        if status == ObjectiveStatus::Pending {
            apply_status_entry(statuses, &key, ObjectiveStatus::Active)?;
        }
        return Ok(Some(objective.id.clone()));
    }
    Ok(None)
}

fn build_dialogue_state(
    variables: &BTreeMap<String, ScenarioValue>,
    items: &BTreeMap<String, u32>,
) -> Result<DialogueState, ScenarioRuntimeError> {
    let mut state = DialogueState::new();
    for (name, value) in variables {
        match value {
            ScenarioValue::Bool(value) => state.set_flag(name, *value)?,
            ScenarioValue::Int(value) => state.set_var(name, *value)?,
            ScenarioValue::Text(_) => {}
        }
    }
    for (name, count) in items {
        state.give_item(name, *count)?;
    }
    Ok(state)
}

fn validate_state_bindings(
    scenario: &ScenarioDocument,
    state: &DialogueState,
) -> Result<(), ScenarioRuntimeError> {
    for name in state.flags().keys() {
        check_declared_kind(scenario, name, ScenarioVariableKind::Bool)?;
    }
    for name in state.vars().keys() {
        check_declared_kind(scenario, name, ScenarioVariableKind::Int)?;
    }
    for name in scenario.variables.keys() {
        match scenario.variable(name).map(|variable| variable.kind) {
            Some(ScenarioVariableKind::Bool) if !state.flags().contains_key(name) => {
                return Err(ScenarioRuntimeError::InvalidState(format!(
                    "в состоянии диалога отсутствует флаг {name:?}"
                )));
            }
            Some(ScenarioVariableKind::Int) if !state.vars().contains_key(name) => {
                return Err(ScenarioRuntimeError::InvalidState(format!(
                    "в состоянии диалога отсутствует переменная {name:?}"
                )));
            }
            _ => {}
        }
    }
    if state.items().len() > MAX_RUNTIME_ITEMS {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "количество предметов рантайма".to_owned(),
            count: state.items().len(),
            limit: MAX_RUNTIME_ITEMS,
        });
    }
    Ok(())
}

fn sync_from_dialogue_state(
    scenario: &ScenarioDocument,
    variables: &mut BTreeMap<String, ScenarioValue>,
    items: &mut BTreeMap<String, u32>,
    state: &DialogueState,
) -> Result<(), ScenarioRuntimeError> {
    validate_state_bindings(scenario, state)?;
    for (name, value) in state.flags() {
        match variables.get_mut(name) {
            Some(ScenarioValue::Bool(slot)) => *slot = *value,
            _ => {
                return Err(ScenarioRuntimeError::InvalidState(format!(
                    "не удалось синхронизировать флаг {name:?}"
                )));
            }
        }
    }
    for (name, value) in state.vars() {
        match variables.get_mut(name) {
            Some(ScenarioValue::Int(slot)) => *slot = *value,
            _ => {
                return Err(ScenarioRuntimeError::InvalidState(format!(
                    "не удалось синхронизировать переменную {name:?}"
                )));
            }
        }
    }
    *items = state.items().clone();
    Ok(())
}

fn apply_effects_tx(
    scenario: &ScenarioDocument,
    variables: &mut BTreeMap<String, ScenarioValue>,
    items: &mut BTreeMap<String, u32>,
    effects: &[DialogueEffect],
    emitted: &mut Vec<String>,
) -> Result<(), ScenarioRuntimeError> {
    for effect in effects {
        apply_effect_tx(scenario, variables, items, effect, emitted)?;
    }
    Ok(())
}

fn apply_effect_tx(
    scenario: &ScenarioDocument,
    variables: &mut BTreeMap<String, ScenarioValue>,
    items: &mut BTreeMap<String, u32>,
    effect: &DialogueEffect,
    emitted: &mut Vec<String>,
) -> Result<(), ScenarioRuntimeError> {
    match effect {
        DialogueEffect::SetFlag { name, value } => {
            check_declared_kind(scenario, name, ScenarioVariableKind::Bool)?;
            variables.insert(name.clone(), ScenarioValue::Bool(*value));
            Ok(())
        }
        DialogueEffect::SetVar { name, value } => {
            check_declared_kind(scenario, name, ScenarioVariableKind::Int)?;
            validate_safe_integer(*value, name)?;
            variables.insert(name.clone(), ScenarioValue::Int(*value));
            Ok(())
        }
        DialogueEffect::AddVar { name, delta } => {
            check_declared_kind(scenario, name, ScenarioVariableKind::Int)?;
            let current = match variables.get(name) {
                Some(ScenarioValue::Int(value)) => *value,
                _ => 0,
            };
            let next = current
                .checked_add(*delta)
                .ok_or_else(|| ScenarioRuntimeError::ArithmeticOverflow(name.clone()))?;
            validate_safe_integer(next, name)?;
            variables.insert(name.clone(), ScenarioValue::Int(next));
            Ok(())
        }
        DialogueEffect::GiveItem { name, count } => give_item_tx(items, name, *count),
        DialogueEffect::TakeItem { name, count } => take_item_tx(items, name, *count),
        DialogueEffect::EmitEvent { name } => {
            validate_name_like(name)?;
            emitted.push(name.clone());
            Ok(())
        }
    }
}

fn give_item_tx(
    items: &mut BTreeMap<String, u32>,
    name: &str,
    count: u32,
) -> Result<(), ScenarioRuntimeError> {
    validate_name_like(name)?;
    if count == 0 {
        return Ok(());
    }
    let current = items.get(name).copied().unwrap_or(0);
    let next = current
        .checked_add(count)
        .ok_or_else(|| ScenarioRuntimeError::ArithmeticOverflow(name.to_owned()))?;
    if !items.contains_key(name) && items.len() >= MAX_RUNTIME_ITEMS {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "количество предметов рантайма".to_owned(),
            count: items.len().saturating_add(1),
            limit: MAX_RUNTIME_ITEMS,
        });
    }
    items.insert(name.to_owned(), next);
    Ok(())
}

fn take_item_tx(
    items: &mut BTreeMap<String, u32>,
    name: &str,
    count: u32,
) -> Result<(), ScenarioRuntimeError> {
    validate_name_like(name)?;
    if count == 0 {
        return Ok(());
    }
    let available = items.get(name).copied().unwrap_or(0);
    if available < count {
        return Err(ScenarioRuntimeError::InsufficientItems {
            name: name.to_owned(),
            available,
            required: count,
        });
    }
    let remaining = available - count;
    if remaining == 0 {
        items.remove(name);
    } else {
        items.insert(name.to_owned(), remaining);
    }
    Ok(())
}

fn complete_objective_tx(
    scenario: &ScenarioDocument,
    scene_id: &str,
    objective_id: &str,
    variables: &mut BTreeMap<String, ScenarioValue>,
    items: &mut BTreeMap<String, u32>,
    statuses: &mut BTreeMap<(String, String), ObjectiveStatus>,
    emitted: &mut Vec<String>,
) -> Result<(), ScenarioRuntimeError> {
    let objective = find_objective(scenario, scene_id, objective_id)?;
    let key = (scene_id.to_owned(), objective_id.to_owned());
    let status = statuses
        .get(&key)
        .copied()
        .unwrap_or(ObjectiveStatus::Pending);
    if status == ObjectiveStatus::Completed {
        return Err(ScenarioRuntimeError::ObjectiveAlreadyCompleted {
            scene: scene_id.to_owned(),
            objective: objective_id.to_owned(),
        });
    }
    if status == ObjectiveStatus::Failed {
        return Err(ScenarioRuntimeError::ObjectiveFailed {
            scene: scene_id.to_owned(),
            objective: objective_id.to_owned(),
        });
    }
    if let Some(condition) = &objective.condition {
        validate_condition_bindings(scenario, condition, 1)?;
        let state = build_dialogue_state(variables, items)?;
        let available = condition
            .evaluate(&state)
            .map_err(ScenarioRuntimeError::Dialogue)?;
        if !available {
            return Err(ScenarioRuntimeError::ObjectiveUnavailable {
                scene: scene_id.to_owned(),
                objective: objective_id.to_owned(),
            });
        }
    }
    apply_effects_tx(scenario, variables, items, &objective.effects, emitted)?;
    apply_status_entry(statuses, &key, ObjectiveStatus::Completed)?;
    Ok(())
}

fn push_log(log: &mut Vec<RuntimeLogEntry>, kind: RuntimeEventKind, name: String) {
    if log.len() >= MAX_RUNTIME_EVENT_LOG {
        let remove = log
            .len()
            .saturating_sub(MAX_RUNTIME_EVENT_LOG)
            .saturating_add(1);
        log.drain(..remove);
    }
    log.push(RuntimeLogEntry { kind, name });
}

fn scenario_fingerprint(scenario: &ScenarioDocument) -> Result<String, ScenarioRuntimeError> {
    let canonical = scenario.to_ogon_string()?;
    let mut hash = FNV_OFFSET_BASIS;
    for byte in canonical.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    Ok(format!("{hash:016x}"))
}

// ---------------------------------------------------------------------------
// OGON serialization
// ---------------------------------------------------------------------------

impl StoryRuntime {
    /// Serialize the runtime state into a canonical [`OgonDocument`].
    pub fn to_ogon(&self) -> Result<OgonDocument, ScenarioRuntimeError> {
        let mut custom = BTreeMap::new();
        custom.insert(
            STORY_RUNTIME_OGON_FORMAT_META_KEY.to_owned(),
            STORY_RUNTIME_OGON_FORMAT.to_owned(),
        );
        custom.insert(
            STORY_RUNTIME_OGON_SCHEMA_META_KEY.to_owned(),
            STORY_RUNTIME_SCHEMA_VERSION.to_string(),
        );
        let metadata = OgonMetadata {
            version: Some(crate::ogon::OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut graph = OgonGraph::new();
        graph
            .add_node(runtime_root_node(self)?)
            .map_err(ScenarioRuntimeError::Ogon)?;
        Ok(OgonDocument::from_graph(graph, metadata))
    }

    /// Serialize the runtime state into a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ScenarioRuntimeError> {
        let document = self.to_ogon()?;
        document.to_ogon().map_err(ScenarioRuntimeError::Ogon)
    }

    /// Parse a runtime state from a strict OGON document against `scenario`.
    pub fn from_ogon(
        scenario: &ScenarioDocument,
        document: &OgonDocument,
    ) -> Result<Self, ScenarioRuntimeError> {
        scenario.validate()?;
        validate_document_bindings(scenario)?;
        let fingerprint = scenario_fingerprint(scenario)?;
        validate_runtime_ogon_metadata(&document.metadata)?;
        reject_extra_ogon_blocks(document)?;

        let root = find_runtime_root(document)?;
        let allowed: BTreeSet<&str> = [
            "version",
            "scenario_fingerprint",
            "current_scene",
            "current_chapter",
            "current_objective",
            "variables",
            "objectives",
            "items",
            "active_dialogue",
            "log",
        ]
        .into_iter()
        .collect();
        reject_unknown_keys(&root.attributes, &allowed, "StoryRuntime")?;

        let version = required_u32_attr(&root.attributes, "version", "StoryRuntime.version")?;
        if version != STORY_RUNTIME_SCHEMA_VERSION {
            return Err(ScenarioRuntimeError::UnsupportedVersion(version));
        }
        let found_fingerprint = required_string_attr(
            &root.attributes,
            "scenario_fingerprint",
            "StoryRuntime.scenario_fingerprint",
        )?;
        if found_fingerprint != fingerprint {
            return Err(ScenarioRuntimeError::IncompatibleScenario {
                expected: fingerprint,
                found: found_fingerprint,
            });
        }
        let current_scene = required_string_attr(
            &root.attributes,
            "current_scene",
            "StoryRuntime.current_scene",
        )?;
        if scenario.scene(&current_scene).is_none() {
            return Err(ScenarioRuntimeError::UnknownScene(current_scene));
        }
        let current_chapter = required_string_attr(
            &root.attributes,
            "current_chapter",
            "StoryRuntime.current_chapter",
        )?;
        let expected_chapter = chapter_for_scene(scenario, &current_scene)?;
        if current_chapter != expected_chapter {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "глава {current_chapter:?} не соответствует сцене {current_scene:?}, ожидается {expected_chapter:?}"
            )));
        }
        let current_objective = optional_string_attr(
            &root.attributes,
            "current_objective",
            "StoryRuntime.current_objective",
        )?;
        if let Some(objective_id) = &current_objective {
            let _ = find_objective(scenario, &current_scene, objective_id)?;
        }
        let variables = parse_saved_variables(scenario, &root.attributes)?;
        let objective_statuses = parse_saved_objectives(scenario, &root.attributes)?;
        let items = parse_saved_items(&root.attributes)?;
        let log = parse_saved_log(&root.attributes)?;
        let active_dialogue = parse_saved_active_dialogue(
            scenario,
            &current_scene,
            &variables,
            &items,
            &root.attributes,
        )?;

        Ok(Self {
            scenario: scenario.clone(),
            fingerprint,
            current_scene,
            current_chapter,
            current_objective,
            variables,
            items,
            objective_statuses,
            active_dialogue,
            log,
        })
    }

    /// Parse a runtime state from a strict OGON string against `scenario`.
    pub fn from_ogon_str(
        scenario: &ScenarioDocument,
        text: &str,
    ) -> Result<Self, ScenarioRuntimeError> {
        if text.trim_start().starts_with('{') {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(
                "ожидался OGON-документ рантайма, получен JSON-подобный заголовок".to_owned(),
            ));
        }
        let document = OgonDocument::parse(text).map_err(ScenarioRuntimeError::Ogon)?;
        Self::from_ogon(scenario, &document)
    }
}

fn validate_runtime_ogon_metadata(metadata: &OgonMetadata) -> Result<(), ScenarioRuntimeError> {
    let version = metadata.version.as_deref().ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonMetadata("отсутствует версия OGON".to_owned())
    })?;
    if version != crate::ogon::OGON_VERSION {
        return Err(ScenarioRuntimeError::InvalidOgonMetadata(format!(
            "неподдерживаемая версия OGON {version:?}, ожидается {:?}",
            crate::ogon::OGON_VERSION
        )));
    }
    let format = metadata
        .custom
        .get(STORY_RUNTIME_OGON_FORMAT_META_KEY)
        .ok_or_else(|| {
            ScenarioRuntimeError::InvalidOgonMetadata("отсутствуют метаданные format".to_owned())
        })?;
    if format != STORY_RUNTIME_OGON_FORMAT {
        return Err(ScenarioRuntimeError::InvalidOgonMetadata(format!(
            "неподдерживаемый формат OGON {format:?}, ожидается {STORY_RUNTIME_OGON_FORMAT:?}"
        )));
    }
    let schema = metadata
        .custom
        .get(STORY_RUNTIME_OGON_SCHEMA_META_KEY)
        .ok_or_else(|| {
            ScenarioRuntimeError::InvalidOgonMetadata("отсутствуют метаданные schema".to_owned())
        })?;
    let schema_version = schema.parse::<u32>().map_err(|_| {
        ScenarioRuntimeError::InvalidOgonMetadata(format!(
            "некорректная версия schema в метаданных OGON: {schema:?}"
        ))
    })?;
    if schema_version != STORY_RUNTIME_SCHEMA_VERSION {
        return Err(ScenarioRuntimeError::UnsupportedVersion(schema_version));
    }
    let allowed: BTreeSet<&str> = [
        STORY_RUNTIME_OGON_FORMAT_META_KEY,
        STORY_RUNTIME_OGON_SCHEMA_META_KEY,
    ]
    .into_iter()
    .collect();
    for key in metadata.custom.keys() {
        if !allowed.contains(key.as_str()) {
            return Err(ScenarioRuntimeError::InvalidOgonMetadata(format!(
                "неизвестный ключ метаданных OGON: {key:?}"
            )));
        }
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(ScenarioRuntimeError::InvalidOgonMetadata(
            "метаданные author/description OGON не используются для состояния рантайма".to_owned(),
        ));
    }
    Ok(())
}

fn reject_extra_ogon_blocks(document: &OgonDocument) -> Result<(), ScenarioRuntimeError> {
    if !document.schemas.is_empty() {
        return Err(ScenarioRuntimeError::InvalidOgonStructure(
            "документ OGON рантайма не должен содержать схемы".to_owned(),
        ));
    }
    if !document.graph.edges.is_empty() {
        return Err(ScenarioRuntimeError::InvalidOgonStructure(
            "документ OGON рантайма не должен содержать рёбра".to_owned(),
        ));
    }
    if !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
    {
        return Err(ScenarioRuntimeError::InvalidOgonStructure(
            "документ OGON рантайма не должен содержать data/table/template блоки".to_owned(),
        ));
    }
    Ok(())
}

fn find_runtime_root(document: &OgonDocument) -> Result<&OgonNode, ScenarioRuntimeError> {
    let mut root: Option<&OgonNode> = None;
    for node in &document.graph.nodes {
        if node.type_name != "StoryRuntime" || node.id != RUNTIME_OGON_ROOT_ID {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "неожиданный узел OGON рантайма {:?} с id {:?}",
                node.type_name, node.id
            )));
        }
        if !node.tags.is_empty() {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(
                "узел StoryRuntime не должен содержать теги".to_owned(),
            ));
        }
        if root.is_some() {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(
                "документ OGON рантайма содержит более одного узла StoryRuntime".to_owned(),
            ));
        }
        root = Some(node);
    }
    root.ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonStructure(
            "документ OGON рантайма не содержит корневой узел StoryRuntime".to_owned(),
        )
    })
}

fn runtime_root_node(runtime: &StoryRuntime) -> Result<OgonNode, ScenarioRuntimeError> {
    let mut root = OgonNode::new("StoryRuntime", RUNTIME_OGON_ROOT_ID);
    root.attributes.insert(
        "version".to_owned(),
        OgonValue::Int(i64::from(STORY_RUNTIME_SCHEMA_VERSION)),
    );
    root.attributes.insert(
        "scenario_fingerprint".to_owned(),
        OgonValue::String(runtime.fingerprint.clone()),
    );
    root.attributes.insert(
        "current_scene".to_owned(),
        OgonValue::String(runtime.current_scene.clone()),
    );
    root.attributes.insert(
        "current_chapter".to_owned(),
        OgonValue::String(runtime.current_chapter.clone()),
    );
    root.attributes.insert(
        "current_objective".to_owned(),
        match &runtime.current_objective {
            Some(id) => OgonValue::String(id.clone()),
            None => OgonValue::Null,
        },
    );
    root.attributes.insert(
        "variables".to_owned(),
        variables_to_ogon(&runtime.scenario, &runtime.variables)?,
    );
    root.attributes.insert(
        "objectives".to_owned(),
        objectives_to_ogon(&runtime.objective_statuses),
    );
    root.attributes
        .insert("items".to_owned(), items_to_ogon(&runtime.items));
    root.attributes.insert(
        "active_dialogue".to_owned(),
        match &runtime.active_dialogue {
            Some(active) => active_dialogue_to_ogon(active)?,
            None => OgonValue::Null,
        },
    );
    root.attributes
        .insert("log".to_owned(), log_to_ogon(&runtime.log));
    Ok(root)
}

fn variables_to_ogon(
    scenario: &ScenarioDocument,
    variables: &BTreeMap<String, ScenarioValue>,
) -> Result<OgonValue, ScenarioRuntimeError> {
    let mut entries = Vec::with_capacity(variables.len());
    for (name, value) in variables {
        let declaration = scenario
            .variable(name)
            .ok_or_else(|| ScenarioRuntimeError::UnknownVariable(name.clone()))?;
        validate_value(declaration.kind, value, name)?;
        let mut obj = BTreeMap::new();
        obj.insert("name".to_owned(), OgonValue::String(name.clone()));
        obj.insert(
            "kind".to_owned(),
            OgonValue::String(variable_kind_name(declaration.kind).to_owned()),
        );
        obj.insert("value".to_owned(), scenario_value_to_ogon(value));
        entries.push(OgonValue::Object(obj));
    }
    Ok(OgonValue::Array(entries))
}

fn scenario_value_to_ogon(value: &ScenarioValue) -> OgonValue {
    match value {
        ScenarioValue::Bool(value) => OgonValue::Bool(*value),
        ScenarioValue::Int(value) => OgonValue::Int(*value),
        ScenarioValue::Text(value) => OgonValue::String(value.clone()),
    }
}

fn scenario_value_from_ogon(
    kind: ScenarioVariableKind,
    value: &OgonValue,
    context: &str,
) -> Result<ScenarioValue, ScenarioRuntimeError> {
    let parsed = match (kind, value) {
        (ScenarioVariableKind::Bool, OgonValue::Bool(value)) => ScenarioValue::Bool(*value),
        (ScenarioVariableKind::Int, OgonValue::Int(value)) => ScenarioValue::Int(*value),
        (ScenarioVariableKind::Text, OgonValue::String(value)) => {
            ScenarioValue::Text(value.clone())
        }
        (kind, value) => {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "{context}: ожидается {}, получено {}",
                variable_kind_name(kind),
                value.type_name()
            )));
        }
    };
    validate_value(kind, &parsed, context)?;
    Ok(parsed)
}

fn objectives_to_ogon(statuses: &BTreeMap<(String, String), ObjectiveStatus>) -> OgonValue {
    let mut entries = Vec::with_capacity(statuses.len());
    for ((scene, objective), status) in statuses {
        if *status == ObjectiveStatus::Pending {
            continue;
        }
        let mut obj = BTreeMap::new();
        obj.insert("scene".to_owned(), OgonValue::String(scene.clone()));
        obj.insert("objective".to_owned(), OgonValue::String(objective.clone()));
        obj.insert(
            "status".to_owned(),
            OgonValue::String(status.as_str().to_owned()),
        );
        entries.push(OgonValue::Object(obj));
    }
    OgonValue::Array(entries)
}

fn items_to_ogon(items: &BTreeMap<String, u32>) -> OgonValue {
    let mut entries = Vec::with_capacity(items.len());
    for (name, count) in items {
        let mut obj = BTreeMap::new();
        obj.insert("name".to_owned(), OgonValue::String(name.clone()));
        obj.insert("count".to_owned(), OgonValue::Int(i64::from(*count)));
        entries.push(OgonValue::Object(obj));
    }
    OgonValue::Array(entries)
}

fn log_to_ogon(log: &[RuntimeLogEntry]) -> OgonValue {
    let mut entries = Vec::with_capacity(log.len());
    for entry in log {
        let mut obj = BTreeMap::new();
        obj.insert(
            "kind".to_owned(),
            OgonValue::String(entry.kind.as_str().to_owned()),
        );
        obj.insert("name".to_owned(), OgonValue::String(entry.name.clone()));
        entries.push(OgonValue::Object(obj));
    }
    OgonValue::Array(entries)
}

fn dialogue_state_to_ogon(state: &DialogueState) -> OgonValue {
    let mut flags = Vec::with_capacity(state.flags().len());
    for (name, value) in state.flags() {
        let mut obj = BTreeMap::new();
        obj.insert("name".to_owned(), OgonValue::String(name.clone()));
        obj.insert("value".to_owned(), OgonValue::Bool(*value));
        flags.push(OgonValue::Object(obj));
    }
    let mut vars = Vec::with_capacity(state.vars().len());
    for (name, value) in state.vars() {
        let mut obj = BTreeMap::new();
        obj.insert("name".to_owned(), OgonValue::String(name.clone()));
        obj.insert("value".to_owned(), OgonValue::Int(*value));
        vars.push(OgonValue::Object(obj));
    }
    let mut items = Vec::with_capacity(state.items().len());
    for (name, count) in state.items() {
        let mut obj = BTreeMap::new();
        obj.insert("name".to_owned(), OgonValue::String(name.clone()));
        obj.insert("count".to_owned(), OgonValue::Int(i64::from(*count)));
        items.push(OgonValue::Object(obj));
    }
    let mut obj = BTreeMap::new();
    obj.insert("flags".to_owned(), OgonValue::Array(flags));
    obj.insert("vars".to_owned(), OgonValue::Array(vars));
    obj.insert("items".to_owned(), OgonValue::Array(items));
    OgonValue::Object(obj)
}

fn active_dialogue_to_ogon(active: &ActiveDialogue) -> Result<OgonValue, ScenarioRuntimeError> {
    let view = active.session.view().ok_or_else(|| {
        ScenarioRuntimeError::InvalidState(
            "активный диалог не имеет текущего представления".to_owned(),
        )
    })?;
    let mut actions = Vec::with_capacity(active.actions.len());
    for action in &active.actions {
        let mut obj = BTreeMap::new();
        match action {
            DialogueAction::Advance => {
                obj.insert("type".to_owned(), OgonValue::String("advance".to_owned()));
            }
            DialogueAction::Choose(index) => {
                obj.insert("type".to_owned(), OgonValue::String("choose".to_owned()));
                let index =
                    i64::try_from(*index).map_err(|_| ScenarioRuntimeError::LimitExceeded {
                        context: "индекс выбора диалога".to_owned(),
                        count: *index,
                        limit: usize::MAX,
                    })?;
                obj.insert("index".to_owned(), OgonValue::Int(index));
            }
        }
        actions.push(OgonValue::Object(obj));
    }
    let OgonValue::Object(mut snapshot) = dialogue_state_to_ogon(active.session.state()) else {
        return Err(ScenarioRuntimeError::InvalidState(
            "внутренняя ошибка сериализации состояния диалога".to_owned(),
        ));
    };
    snapshot.insert(
        "node_id".to_owned(),
        OgonValue::String(view.node_id.clone()),
    );
    snapshot.insert(
        "page_index".to_owned(),
        OgonValue::Int(i64::try_from(view.page_index).map_err(|_| {
            ScenarioRuntimeError::LimitExceeded {
                context: "индекс страницы диалога".to_owned(),
                count: view.page_index,
                limit: usize::MAX,
            }
        })?),
    );
    let mut obj = BTreeMap::new();
    obj.insert("scene".to_owned(), OgonValue::String(active.scene.clone()));
    obj.insert(
        "dialogue_id".to_owned(),
        OgonValue::String(active.dialogue_id.clone()),
    );
    obj.insert(
        "start_state".to_owned(),
        dialogue_state_to_ogon(&active.start_state),
    );
    obj.insert("actions".to_owned(), OgonValue::Array(actions));
    obj.insert("snapshot".to_owned(), OgonValue::Object(snapshot));
    Ok(OgonValue::Object(obj))
}

// ---------------------------------------------------------------------------
// OGON parsing
// ---------------------------------------------------------------------------

fn reject_unknown_keys(
    map: &BTreeMap<String, OgonValue>,
    allowed: &BTreeSet<&str>,
    context: &str,
) -> Result<(), ScenarioRuntimeError> {
    for key in map.keys() {
        if !allowed.contains(key.as_str()) {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "неизвестное поле {key:?} в {context}"
            )));
        }
    }
    Ok(())
}

fn required_attr<'a>(
    map: &'a BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<&'a OgonValue, ScenarioRuntimeError> {
    map.get(key).ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonStructure(format!("отсутствует поле {context}"))
    })
}

fn required_string_attr(
    map: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<String, ScenarioRuntimeError> {
    let value = required_attr(map, key, context)?;
    value.as_str().map(str::to_owned).ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonStructure(format!("поле {context} должно быть строкой"))
    })
}

fn optional_string_attr(
    map: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<Option<String>, ScenarioRuntimeError> {
    match map.get(key) {
        None | Some(OgonValue::Null) => Ok(None),
        Some(OgonValue::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
            "поле {context} должно быть строкой или null"
        ))),
    }
}

fn required_u32_attr(
    map: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<u32, ScenarioRuntimeError> {
    let value = required_attr(map, key, context)?;
    let int = value.as_int().ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonStructure(format!("поле {context} должно быть целым"))
    })?;
    u32::try_from(int).map_err(|_| {
        ScenarioRuntimeError::InvalidOgonStructure(format!(
            "поле {context} вне диапазона u32: {int}"
        ))
    })
}

fn required_array_attr<'a>(
    map: &'a BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<&'a [OgonValue], ScenarioRuntimeError> {
    let value = required_attr(map, key, context)?;
    value.as_array().ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonStructure(format!("поле {context} должно быть массивом"))
    })
}

fn required_object<'a>(
    value: &'a OgonValue,
    context: &str,
) -> Result<&'a BTreeMap<String, OgonValue>, ScenarioRuntimeError> {
    value.as_object().ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })
}

fn required_non_negative_usize(
    value: &OgonValue,
    context: &str,
) -> Result<usize, ScenarioRuntimeError> {
    let int = value.as_int().ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonStructure(format!("{context} должен быть целым"))
    })?;
    usize::try_from(int).map_err(|_| {
        ScenarioRuntimeError::InvalidOgonStructure(format!(
            "{context} должно быть неотрицательным целым: {int}"
        ))
    })
}

fn parse_saved_variables(
    scenario: &ScenarioDocument,
    attrs: &BTreeMap<String, OgonValue>,
) -> Result<BTreeMap<String, ScenarioValue>, ScenarioRuntimeError> {
    let values = required_array_attr(attrs, "variables", "StoryRuntime.variables")?;
    if values.len() > MAX_RUNTIME_VARIABLES {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "количество переменных рантайма".to_owned(),
            count: values.len(),
            limit: MAX_RUNTIME_VARIABLES,
        });
    }
    let mut variables = BTreeMap::new();
    for (index, value) in values.iter().enumerate() {
        let context = format!("StoryRuntime.variables[{index}]");
        let obj = required_object(value, &context)?;
        let allowed: BTreeSet<&str> = ["name", "kind", "value"].into_iter().collect();
        reject_unknown_keys(obj, &allowed, &context)?;
        let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
        let kind_text = required_string_attr(obj, "kind", &format!("{context}.kind"))?;
        let declared = scenario
            .variable(&name)
            .ok_or_else(|| ScenarioRuntimeError::UnknownVariable(name.clone()))?;
        let declared_kind = variable_kind_name(declared.kind);
        if kind_text != declared_kind {
            return Err(ScenarioRuntimeError::VariableKindMismatch {
                name,
                expected: declared_kind.to_owned(),
                actual: kind_text,
            });
        }
        if variables.contains_key(&name) {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "повторяющаяся переменная рантайма {name:?}"
            )));
        }
        let raw = required_attr(obj, "value", &format!("{context}.value"))?;
        let parsed = scenario_value_from_ogon(declared.kind, raw, &format!("{context}.value"))?;
        variables.insert(name, parsed);
    }
    if variables.len() != scenario.variables.len() {
        return Err(ScenarioRuntimeError::InvalidOgonStructure(
            "сохранение рантайма должно содержать все объявленные переменные сценария".to_owned(),
        ));
    }
    Ok(variables)
}

fn parse_saved_objectives(
    scenario: &ScenarioDocument,
    attrs: &BTreeMap<String, OgonValue>,
) -> Result<BTreeMap<(String, String), ObjectiveStatus>, ScenarioRuntimeError> {
    let values = required_array_attr(attrs, "objectives", "StoryRuntime.objectives")?;
    if values.len() > MAX_RUNTIME_OBJECTIVE_STATUSES {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "количество статусов целей рантайма".to_owned(),
            count: values.len(),
            limit: MAX_RUNTIME_OBJECTIVE_STATUSES,
        });
    }
    let mut statuses = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for (index, value) in values.iter().enumerate() {
        let context = format!("StoryRuntime.objectives[{index}]");
        let obj = required_object(value, &context)?;
        let allowed: BTreeSet<&str> = ["scene", "objective", "status"].into_iter().collect();
        reject_unknown_keys(obj, &allowed, &context)?;
        let scene = required_string_attr(obj, "scene", &format!("{context}.scene"))?;
        let objective = required_string_attr(obj, "objective", &format!("{context}.objective"))?;
        let status_text = required_string_attr(obj, "status", &format!("{context}.status"))?;
        let status = ObjectiveStatus::parse(&status_text).ok_or_else(|| {
            ScenarioRuntimeError::InvalidOgonStructure(format!(
                "{context}.status имеет недопустимое значение {status_text:?}"
            ))
        })?;
        let _ = find_objective(scenario, &scene, &objective)?;
        let key = (scene, objective);
        if !seen.insert(key.clone()) {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "повторяющийся статус цели {:?} сцены {:?}",
                key.1, key.0
            )));
        }
        if status != ObjectiveStatus::Pending {
            statuses.insert(key, status);
        }
    }
    Ok(statuses)
}

fn parse_saved_items(
    attrs: &BTreeMap<String, OgonValue>,
) -> Result<BTreeMap<String, u32>, ScenarioRuntimeError> {
    let values = required_array_attr(attrs, "items", "StoryRuntime.items")?;
    if values.len() > MAX_RUNTIME_ITEMS {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "количество предметов рантайма".to_owned(),
            count: values.len(),
            limit: MAX_RUNTIME_ITEMS,
        });
    }
    let mut items = BTreeMap::new();
    for (index, value) in values.iter().enumerate() {
        let context = format!("StoryRuntime.items[{index}]");
        let obj = required_object(value, &context)?;
        let allowed: BTreeSet<&str> = ["name", "count"].into_iter().collect();
        reject_unknown_keys(obj, &allowed, &context)?;
        let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
        validate_name_like(&name)?;
        let count_raw = required_attr(obj, "count", &format!("{context}.count"))?;
        let count_int = count_raw.as_int().ok_or_else(|| {
            ScenarioRuntimeError::InvalidOgonStructure(format!("{context}.count должно быть целым"))
        })?;
        let count = u32::try_from(count_int).map_err(|_| {
            ScenarioRuntimeError::InvalidOgonStructure(format!(
                "{context}.count вне диапазона u32: {count_int}"
            ))
        })?;
        if count == 0 {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "{context}.count должен быть >= 1"
            )));
        }
        if items.insert(name.clone(), count).is_some() {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "повторяющийся предмет рантайма {name:?}"
            )));
        }
    }
    Ok(items)
}

fn parse_saved_log(
    attrs: &BTreeMap<String, OgonValue>,
) -> Result<Vec<RuntimeLogEntry>, ScenarioRuntimeError> {
    let values = required_array_attr(attrs, "log", "StoryRuntime.log")?;
    if values.len() > MAX_RUNTIME_EVENT_LOG {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: "размер журнала событий рантайма".to_owned(),
            count: values.len(),
            limit: MAX_RUNTIME_EVENT_LOG,
        });
    }
    let mut log = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        let context = format!("StoryRuntime.log[{index}]");
        let obj = required_object(value, &context)?;
        let allowed: BTreeSet<&str> = ["kind", "name"].into_iter().collect();
        reject_unknown_keys(obj, &allowed, &context)?;
        let kind_text = required_string_attr(obj, "kind", &format!("{context}.kind"))?;
        let kind = RuntimeEventKind::parse(&kind_text).ok_or_else(|| {
            ScenarioRuntimeError::InvalidOgonStructure(format!(
                "{context}.kind имеет недопустимое значение {kind_text:?}"
            ))
        })?;
        let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
        validate_name_like(&name)?;
        log.push(RuntimeLogEntry { kind, name });
    }
    Ok(log)
}

fn parse_saved_state_map(
    map: &BTreeMap<String, OgonValue>,
    context: &str,
) -> Result<DialogueState, ScenarioRuntimeError> {
    let mut state = DialogueState::new();
    let flags_values = required_array_attr(map, "flags", &format!("{context}.flags"))?;
    if flags_values.len() > MAX_DIALOGUE_FLAGS {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: format!("{context}.flags"),
            count: flags_values.len(),
            limit: MAX_DIALOGUE_FLAGS,
        });
    }
    let mut flag_names = BTreeSet::new();
    for (index, value) in flags_values.iter().enumerate() {
        let item_context = format!("{context}.flags[{index}]");
        let obj = required_object(value, &item_context)?;
        let allowed: BTreeSet<&str> = ["name", "value"].into_iter().collect();
        reject_unknown_keys(obj, &allowed, &item_context)?;
        let name = required_string_attr(obj, "name", &format!("{item_context}.name"))?;
        let flag_value = required_attr(obj, "value", &format!("{item_context}.value"))?
            .as_bool()
            .ok_or_else(|| {
                ScenarioRuntimeError::InvalidOgonStructure(format!(
                    "{item_context}.value должен быть bool"
                ))
            })?;
        if !flag_names.insert(name.clone()) {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "повторяющийся флаг {name:?} в {context}"
            )));
        }
        state.set_flag(&name, flag_value)?;
    }

    let vars_values = required_array_attr(map, "vars", &format!("{context}.vars"))?;
    if vars_values.len() > MAX_DIALOGUE_VARIABLES {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: format!("{context}.vars"),
            count: vars_values.len(),
            limit: MAX_DIALOGUE_VARIABLES,
        });
    }
    let mut var_names = BTreeSet::new();
    for (index, value) in vars_values.iter().enumerate() {
        let item_context = format!("{context}.vars[{index}]");
        let obj = required_object(value, &item_context)?;
        let allowed: BTreeSet<&str> = ["name", "value"].into_iter().collect();
        reject_unknown_keys(obj, &allowed, &item_context)?;
        let name = required_string_attr(obj, "name", &format!("{item_context}.name"))?;
        let int_value = required_attr(obj, "value", &format!("{item_context}.value"))?
            .as_int()
            .ok_or_else(|| {
                ScenarioRuntimeError::InvalidOgonStructure(format!(
                    "{item_context}.value должно быть целым"
                ))
            })?;
        if !var_names.insert(name.clone()) {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "повторяющаяся переменная {name:?} в {context}"
            )));
        }
        state.set_var(&name, int_value)?;
    }

    let items_values = required_array_attr(map, "items", &format!("{context}.items"))?;
    if items_values.len() > MAX_RUNTIME_ITEMS {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: format!("{context}.items"),
            count: items_values.len(),
            limit: MAX_RUNTIME_ITEMS,
        });
    }
    let mut item_names = BTreeSet::new();
    for (index, value) in items_values.iter().enumerate() {
        let item_context = format!("{context}.items[{index}]");
        let obj = required_object(value, &item_context)?;
        let allowed: BTreeSet<&str> = ["name", "count"].into_iter().collect();
        reject_unknown_keys(obj, &allowed, &item_context)?;
        let name = required_string_attr(obj, "name", &format!("{item_context}.name"))?;
        let count_int = required_attr(obj, "count", &format!("{item_context}.count"))?
            .as_int()
            .ok_or_else(|| {
                ScenarioRuntimeError::InvalidOgonStructure(format!(
                    "{item_context}.count должно быть целым"
                ))
            })?;
        let count = u32::try_from(count_int).map_err(|_| {
            ScenarioRuntimeError::InvalidOgonStructure(format!(
                "{item_context}.count вне диапазона u32: {count_int}"
            ))
        })?;
        if count == 0 {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "{item_context}.count должен быть >= 1"
            )));
        }
        if !item_names.insert(name.clone()) {
            return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                "повторяющийся предмет {name:?} в {context}"
            )));
        }
        state.give_item(&name, count)?;
    }
    Ok(state)
}

fn parse_saved_actions(
    value: &OgonValue,
    context: &str,
) -> Result<Vec<DialogueAction>, ScenarioRuntimeError> {
    let values = value.as_array().ok_or_else(|| {
        ScenarioRuntimeError::InvalidOgonStructure(format!("{context} должен быть массивом"))
    })?;
    if values.len() > MAX_RUNTIME_DIALOGUE_ACTIONS {
        return Err(ScenarioRuntimeError::LimitExceeded {
            context: context.to_owned(),
            count: values.len(),
            limit: MAX_RUNTIME_DIALOGUE_ACTIONS,
        });
    }
    let mut actions = Vec::with_capacity(values.len());
    for (index, item) in values.iter().enumerate() {
        let item_context = format!("{context}[{index}]");
        let obj = required_object(item, &item_context)?;
        let kind = required_string_attr(obj, "type", &format!("{item_context}.type"))?;
        match kind.as_str() {
            "advance" => {
                let allowed: BTreeSet<&str> = ["type"].into_iter().collect();
                reject_unknown_keys(obj, &allowed, &item_context)?;
                actions.push(DialogueAction::Advance);
            }
            "choose" => {
                let allowed: BTreeSet<&str> = ["type", "index"].into_iter().collect();
                reject_unknown_keys(obj, &allowed, &item_context)?;
                let raw = required_attr(obj, "index", &format!("{item_context}.index"))?;
                let index = required_non_negative_usize(raw, &format!("{item_context}.index"))?;
                actions.push(DialogueAction::Choose(index));
            }
            other => {
                return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
                    "{item_context}.type имеет недопустимое значение {other:?}"
                )));
            }
        }
    }
    Ok(actions)
}

fn parse_saved_active_dialogue(
    scenario: &ScenarioDocument,
    current_scene: &str,
    variables: &BTreeMap<String, ScenarioValue>,
    items: &BTreeMap<String, u32>,
    attrs: &BTreeMap<String, OgonValue>,
) -> Result<Option<ActiveDialogue>, ScenarioRuntimeError> {
    let raw = required_attr(attrs, "active_dialogue", "StoryRuntime.active_dialogue")?;
    if raw == &OgonValue::Null {
        return Ok(None);
    }
    let context = "StoryRuntime.active_dialogue";
    let obj = required_object(raw, context)?;
    let allowed: BTreeSet<&str> = ["scene", "dialogue_id", "start_state", "actions", "snapshot"]
        .into_iter()
        .collect();
    reject_unknown_keys(obj, &allowed, context)?;
    let scene = required_string_attr(obj, "scene", &format!("{context}.scene"))?;
    if scene != current_scene {
        return Err(ScenarioRuntimeError::InvalidOgonStructure(format!(
            "активный диалог в сцене {scene:?} не совпадает с текущей сценой {current_scene:?}"
        )));
    }
    let dialogue_id = required_string_attr(obj, "dialogue_id", &format!("{context}.dialogue_id"))?;
    let scene_record = scenario
        .scene(&scene)
        .ok_or_else(|| ScenarioRuntimeError::UnknownScene(scene.clone()))?;
    let graph = scene_record
        .dialogues
        .iter()
        .find(|dialogue| dialogue.id == dialogue_id)
        .map(|dialogue| dialogue.graph.clone())
        .ok_or_else(|| ScenarioRuntimeError::UnknownDialogue {
            scene: scene.clone(),
            dialogue: dialogue_id.clone(),
        })?;

    let start_state = parse_saved_dialogue_state(
        required_attr(obj, "start_state", &format!("{context}.start_state"))?,
        &format!("{context}.start_state"),
    )?;
    validate_state_bindings(scenario, &start_state)?;
    let actions = parse_saved_actions(
        required_attr(obj, "actions", &format!("{context}.actions"))?,
        &format!("{context}.actions"),
    )?;
    let snapshot = required_attr(obj, "snapshot", &format!("{context}.snapshot"))?;
    let snapshot_map = required_object(snapshot, &format!("{context}.snapshot"))?;
    let snapshot_allowed: BTreeSet<&str> = ["node_id", "page_index", "flags", "vars", "items"]
        .into_iter()
        .collect();
    reject_unknown_keys(
        snapshot_map,
        &snapshot_allowed,
        &format!("{context}.snapshot"),
    )?;
    let expected_node = required_string_attr(
        snapshot_map,
        "node_id",
        &format!("{context}.snapshot.node_id"),
    )?;
    let expected_page = required_non_negative_usize(
        required_attr(
            snapshot_map,
            "page_index",
            &format!("{context}.snapshot.page_index"),
        )?,
        &format!("{context}.snapshot.page_index"),
    )?;
    let snapshot_state = parse_saved_state_map(snapshot_map, &format!("{context}.snapshot"))?;
    validate_state_bindings(scenario, &snapshot_state)?;

    let session = replay_dialogue_session(
        graph,
        &start_state,
        &actions,
        &snapshot_state,
        &expected_node,
        expected_page,
    )?;
    verify_saved_variables(scenario, variables, items, &snapshot_state)?;
    Ok(Some(ActiveDialogue {
        scene,
        dialogue_id,
        session,
        start_state,
        actions,
    }))
}

fn parse_saved_dialogue_state(
    value: &OgonValue,
    context: &str,
) -> Result<DialogueState, ScenarioRuntimeError> {
    let map = required_object(value, context)?;
    let allowed: BTreeSet<&str> = ["flags", "vars", "items"].into_iter().collect();
    reject_unknown_keys(map, &allowed, context)?;
    parse_saved_state_map(map, context)
}

fn replay_dialogue_session(
    graph: crate::dialogue::DialogueGraph,
    start_state: &DialogueState,
    actions: &[DialogueAction],
    snapshot_state: &DialogueState,
    expected_node: &str,
    expected_page: usize,
) -> Result<DialogueSession, ScenarioRuntimeError> {
    let (mut session, _) = DialogueSession::new(graph, start_state.clone()).map_err(|error| {
        ScenarioRuntimeError::InvalidState(format!("ошибка запуска сохранённого диалога: {error}"))
    })?;
    for action in actions {
        let result = match action {
            DialogueAction::Advance => session.advance_page(),
            DialogueAction::Choose(index) => session.select_choice(*index),
        };
        if let Err(error) = result {
            return Err(ScenarioRuntimeError::InvalidState(format!(
                "ошибка воспроизведения действия диалога: {error}"
            )));
        }
    }
    let view = session.view().ok_or_else(|| {
        ScenarioRuntimeError::InvalidState("сохранённый активный диалог уже завершён".to_owned())
    })?;
    if view.node_id != expected_node || view.page_index != expected_page {
        return Err(ScenarioRuntimeError::InvalidState(format!(
            "состояние диалога не совпадает со снимком: узел/страница {:?}/{} != {expected_node:?}/{expected_page}",
            view.node_id, view.page_index
        )));
    }
    if session.state() != snapshot_state {
        return Err(ScenarioRuntimeError::InvalidState(
            "состояние переменных диалога не совпадает со снимком".to_owned(),
        ));
    }
    Ok(session)
}

fn verify_saved_variables(
    scenario: &ScenarioDocument,
    variables: &BTreeMap<String, ScenarioValue>,
    items: &BTreeMap<String, u32>,
    state: &DialogueState,
) -> Result<(), ScenarioRuntimeError> {
    for (name, declaration) in &scenario.variables {
        match (declaration.kind, variables.get(name)) {
            (ScenarioVariableKind::Bool, Some(ScenarioValue::Bool(saved))) => {
                if *saved != state.flag(name) {
                    return Err(ScenarioRuntimeError::InvalidState(format!(
                        "сохранённый флаг {name:?} не совпадает с активным диалогом"
                    )));
                }
            }
            (ScenarioVariableKind::Int, Some(ScenarioValue::Int(saved))) => {
                if *saved != state.var(name) {
                    return Err(ScenarioRuntimeError::InvalidState(format!(
                        "сохранённая переменная {name:?} не совпадает с активным диалогом"
                    )));
                }
            }
            (ScenarioVariableKind::Text, Some(ScenarioValue::Text(_))) => {}
            _ => {
                return Err(ScenarioRuntimeError::InvalidState(format!(
                    "сохранённая переменная {name:?} не соответствует объявлению"
                )));
            }
        }
    }
    if items != state.items() {
        return Err(ScenarioRuntimeError::InvalidState(
            "сохранённый инвентарь не совпадает с активным диалогом".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialogue::{
        CompareOp, DialogueChoice, DialogueCondition, DialogueEffect, DialogueGraph, DialogueNode,
    };
    use crate::scenario::{
        LocalizedText, ScenarioChapter, ScenarioDialogue, ScenarioObjective, ScenarioScene,
        ScenarioVariable, SCENARIO_SCHEMA_VERSION,
    };

    fn loc(ru: &str, en: &str) -> LocalizedText {
        LocalizedText::new(ru, en)
    }

    fn bool_var(initial: bool) -> ScenarioVariable {
        ScenarioVariable {
            kind: ScenarioVariableKind::Bool,
            initial: ScenarioValue::Bool(initial),
            description: None,
        }
    }

    fn int_var(initial: i64) -> ScenarioVariable {
        ScenarioVariable {
            kind: ScenarioVariableKind::Int,
            initial: ScenarioValue::Int(initial),
            description: None,
        }
    }

    fn text_var(initial: &str) -> ScenarioVariable {
        ScenarioVariable {
            kind: ScenarioVariableKind::Text,
            initial: ScenarioValue::Text(initial.to_owned()),
            description: None,
        }
    }

    fn elder_graph() -> DialogueGraph {
        DialogueGraph {
            version: 1,
            start: Some("intro".to_owned()),
            title: Some("Elder talk".to_owned()),
            nodes: vec![
                DialogueNode {
                    id: "intro".to_owned(),
                    speaker: "Elder".to_owned(),
                    portrait: None,
                    lines: vec!["Привет, путник.".to_owned(), "Что выберешь?".to_owned()],
                    next: None,
                    choices: vec![
                        DialogueChoice {
                            text: "Помогу".to_owned(),
                            next: Some("accepted".to_owned()),
                            condition: None,
                            effects: vec![
                                DialogueEffect::SetFlag {
                                    name: "has_met_elder".to_owned(),
                                    value: true,
                                },
                                DialogueEffect::SetVar {
                                    name: "gold".to_owned(),
                                    value: 20,
                                },
                                DialogueEffect::EmitEvent {
                                    name: "quest.accepted".to_owned(),
                                },
                            ],
                        },
                        DialogueChoice {
                            text: "Показать ключ".to_owned(),
                            next: Some("secret".to_owned()),
                            condition: Some(DialogueCondition::Flag {
                                name: "has_key".to_owned(),
                                value: Some(true),
                            }),
                            effects: vec![DialogueEffect::EmitEvent {
                                name: "secret.shown".to_owned(),
                            }],
                        },
                        DialogueChoice {
                            text: "Уйти".to_owned(),
                            next: None,
                            condition: None,
                            effects: Vec::new(),
                        },
                    ],
                    on_enter: vec![
                        DialogueEffect::EmitEvent {
                            name: "sfx.hello".to_owned(),
                        },
                        DialogueEffect::GiveItem {
                            name: "bread".to_owned(),
                            count: 1,
                        },
                    ],
                },
                DialogueNode {
                    id: "accepted".to_owned(),
                    speaker: "Elder".to_owned(),
                    portrait: None,
                    lines: vec!["Спасибо.".to_owned()],
                    next: None,
                    choices: Vec::new(),
                    on_enter: vec![DialogueEffect::AddVar {
                        name: "gold".to_owned(),
                        delta: 5,
                    }],
                },
                DialogueNode {
                    id: "secret".to_owned(),
                    speaker: "Elder".to_owned(),
                    portrait: None,
                    lines: vec!["У тебя есть ключ.".to_owned()],
                    next: None,
                    choices: Vec::new(),
                    on_enter: Vec::new(),
                },
            ],
        }
    }

    fn village_scene() -> ScenarioScene {
        ScenarioScene {
            id: "village".to_owned(),
            title: loc("Деревня", "Village"),
            summary: None,
            location: Some("loc.village".to_owned()),
            objectives: vec![ScenarioObjective {
                id: "meet_elder".to_owned(),
                text: loc("Поговорить со старейшиной", "Meet the elder"),
                condition: Some(DialogueCondition::Flag {
                    name: "has_met_elder".to_owned(),
                    value: Some(false),
                }),
                effects: vec![
                    DialogueEffect::SetFlag {
                        name: "quest_started".to_owned(),
                        value: true,
                    },
                    DialogueEffect::AddVar {
                        name: "gold".to_owned(),
                        delta: 5,
                    },
                    DialogueEffect::EmitEvent {
                        name: "quest.started".to_owned(),
                    },
                    DialogueEffect::GiveItem {
                        name: "map".to_owned(),
                        count: 1,
                    },
                ],
            }],
            dialogues: vec![ScenarioDialogue {
                id: "elder_talk".to_owned(),
                title: Some(loc("Разговор", "Talk")),
                graph: elder_graph(),
            }],
            notes: None,
            next_scenes: vec!["forest".to_owned(), "camp".to_owned()],
        }
    }

    fn forest_scene() -> ScenarioScene {
        ScenarioScene {
            id: "forest".to_owned(),
            title: loc("Лес", "Forest"),
            summary: None,
            location: None,
            objectives: vec![ScenarioObjective {
                id: "find_key".to_owned(),
                text: loc("Найти ключ", "Find key"),
                condition: Some(DialogueCondition::VarCompare {
                    name: "gold".to_owned(),
                    op: CompareOp::Ge,
                    value: 20,
                }),
                effects: vec![
                    DialogueEffect::SetFlag {
                        name: "has_key".to_owned(),
                        value: true,
                    },
                    DialogueEffect::GiveItem {
                        name: "key".to_owned(),
                        count: 1,
                    },
                ],
            }],
            dialogues: Vec::new(),
            notes: None,
            next_scenes: vec!["camp".to_owned()],
        }
    }

    fn camp_scene() -> ScenarioScene {
        ScenarioScene {
            id: "camp".to_owned(),
            title: loc("Лагерь", "Camp"),
            summary: None,
            location: None,
            objectives: Vec::new(),
            dialogues: Vec::new(),
            notes: None,
            next_scenes: Vec::new(),
        }
    }

    fn sample_document() -> ScenarioDocument {
        let mut scenes = BTreeMap::new();
        scenes.insert("village".to_owned(), village_scene());
        scenes.insert("forest".to_owned(), forest_scene());
        scenes.insert("camp".to_owned(), camp_scene());
        let mut variables = BTreeMap::new();
        variables.insert("gold".to_owned(), int_var(10));
        variables.insert("has_key".to_owned(), bool_var(false));
        variables.insert("has_met_elder".to_owned(), bool_var(false));
        variables.insert("quest_started".to_owned(), bool_var(false));
        variables.insert("player_name".to_owned(), text_var("Hero"));
        ScenarioDocument {
            version: SCENARIO_SCHEMA_VERSION,
            title: loc("История", "Story"),
            author: Some("Author".to_owned()),
            description: None,
            chapters: vec![
                ScenarioChapter {
                    id: "ch1".to_owned(),
                    title: loc("Глава 1", "Chapter 1"),
                    summary: None,
                    scenes: vec!["village".to_owned(), "forest".to_owned()],
                },
                ScenarioChapter {
                    id: "ch2".to_owned(),
                    title: loc("Глава 2", "Chapter 2"),
                    summary: None,
                    scenes: vec!["camp".to_owned()],
                },
            ],
            scenes,
            variables,
            start_scene: Some("village".to_owned()),
        }
    }

    fn started(doc: &ScenarioDocument) -> StoryRuntime {
        match StoryRuntime::new(doc, RuntimeInitialState::default()) {
            Ok(runtime) => runtime,
            Err(error) => panic!("unexpected runtime error: {error}"),
        }
    }

    fn int_value(runtime: &StoryRuntime, name: &str) -> i64 {
        match runtime.get_variable(name) {
            Ok(ScenarioValue::Int(value)) => *value,
            other => panic!("expected int variable {name}: {other:?}"),
        }
    }

    #[test]
    fn new_validates_document_and_initial_state() {
        let mut bad_doc = sample_document();
        bad_doc.version = 2;
        assert_eq!(
            StoryRuntime::new(&bad_doc, RuntimeInitialState::default()).err(),
            Some(ScenarioRuntimeError::InvalidDocument(
                ScenarioError::UnsupportedVersion(2)
            ))
        );

        let doc = sample_document();
        let bad = RuntimeInitialState {
            scene: Some("missing".to_owned()),
            ..RuntimeInitialState::default()
        };
        assert_eq!(
            StoryRuntime::new(&doc, bad).err(),
            Some(ScenarioRuntimeError::UnknownScene("missing".to_owned()))
        );

        let mut overrides = BTreeMap::new();
        overrides.insert("ghost".to_owned(), ScenarioValue::Int(1));
        let bad = RuntimeInitialState {
            variables: overrides,
            ..RuntimeInitialState::default()
        };
        assert_eq!(
            StoryRuntime::new(&doc, bad).err(),
            Some(ScenarioRuntimeError::UnknownVariable("ghost".to_owned()))
        );

        let mut overrides = BTreeMap::new();
        overrides.insert("gold".to_owned(), ScenarioValue::Bool(true));
        let bad = RuntimeInitialState {
            variables: overrides,
            ..RuntimeInitialState::default()
        };
        assert_eq!(
            StoryRuntime::new(&doc, bad).err(),
            Some(ScenarioRuntimeError::VariableKindMismatch {
                name: "gold".to_owned(),
                expected: "int".to_owned(),
                actual: "bool".to_owned(),
            })
        );

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "gold".to_owned(),
            ScenarioValue::Int(MAX_SAFE_JSON_INTEGER + 1),
        );
        let bad = RuntimeInitialState {
            variables: overrides,
            ..RuntimeInitialState::default()
        };
        assert!(matches!(
            StoryRuntime::new(&doc, bad).err(),
            Some(ScenarioRuntimeError::IntegerOutOfSafeRange { .. })
        ));

        let mut overrides = BTreeMap::new();
        overrides.insert("player_name".to_owned(), ScenarioValue::Text(String::new()));
        let bad = RuntimeInitialState {
            variables: overrides,
            ..RuntimeInitialState::default()
        };
        assert!(matches!(
            StoryRuntime::new(&doc, bad).err(),
            Some(ScenarioRuntimeError::InvalidText(_))
        ));

        let bad = RuntimeInitialState {
            objective_statuses: vec![
                RuntimeObjectiveState {
                    scene: "village".to_owned(),
                    objective: "meet_elder".to_owned(),
                    status: ObjectiveStatus::Completed,
                },
                RuntimeObjectiveState {
                    scene: "village".to_owned(),
                    objective: "meet_elder".to_owned(),
                    status: ObjectiveStatus::Failed,
                },
            ],
            ..RuntimeInitialState::default()
        };
        assert!(matches!(
            StoryRuntime::new(&doc, bad).err(),
            Some(ScenarioRuntimeError::InvalidState(_))
        ));

        let good = RuntimeInitialState {
            scene: Some("forest".to_owned()),
            current_objective: Some("find_key".to_owned()),
            ..RuntimeInitialState::default()
        };
        let runtime = StoryRuntime::new(&doc, good);
        assert!(runtime.is_ok());
        if let Ok(runtime) = runtime {
            assert_eq!(runtime.current_scene(), "forest");
            assert_eq!(runtime.current_chapter(), "ch1");
            assert_eq!(runtime.current_objective(), Some("find_key"));
            assert_eq!(
                runtime.objective_status("forest", "find_key"),
                Ok(ObjectiveStatus::Active)
            );
        }
    }

    #[test]
    fn rejects_binding_errors_for_unknown_and_wrong_kind_variables() {
        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            if let Some(objective) = scene.objectives.first_mut() {
                objective.effects.push(DialogueEffect::SetFlag {
                    name: "ghost".to_owned(),
                    value: true,
                });
            }
        }
        assert_eq!(
            StoryRuntime::new(&doc, RuntimeInitialState::default()).err(),
            Some(ScenarioRuntimeError::UnknownVariable("ghost".to_owned()))
        );

        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            if let Some(dialogue) = scene.dialogues.first_mut() {
                if let Some(node) = dialogue.graph.nodes.get_mut(1) {
                    node.on_enter.push(DialogueEffect::SetVar {
                        name: "has_key".to_owned(),
                        value: 1,
                    });
                }
            }
        }
        assert_eq!(
            StoryRuntime::new(&doc, RuntimeInitialState::default()).err(),
            Some(ScenarioRuntimeError::VariableKindMismatch {
                name: "has_key".to_owned(),
                expected: "int".to_owned(),
                actual: "bool".to_owned(),
            })
        );

        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            if let Some(objective) = scene.objectives.first_mut() {
                objective.condition = Some(DialogueCondition::VarCompare {
                    name: "has_key".to_owned(),
                    op: CompareOp::Eq,
                    value: 0,
                });
            }
        }
        assert!(matches!(
            StoryRuntime::new(&doc, RuntimeInitialState::default()).err(),
            Some(ScenarioRuntimeError::VariableKindMismatch { .. })
        ));
    }

    #[test]
    fn progress_scene_objectives_variables_and_log() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        assert_eq!(runtime.current_scene(), "village");
        assert_eq!(runtime.current_chapter(), "ch1");
        assert_eq!(runtime.current_objective(), Some("meet_elder"));
        assert!(!runtime.is_at_end());
        assert_eq!(int_value(&runtime, "gold"), 10);

        assert_eq!(
            runtime.objective_available("village", "meet_elder"),
            Ok(true)
        );
        assert_eq!(
            runtime.set_variable("has_met_elder", ScenarioValue::Bool(true)),
            Ok(())
        );
        assert_eq!(
            runtime.objective_available("village", "meet_elder"),
            Ok(false)
        );
        assert_eq!(
            runtime.complete_objective("meet_elder").err(),
            Some(ScenarioRuntimeError::ObjectiveUnavailable {
                scene: "village".to_owned(),
                objective: "meet_elder".to_owned(),
            })
        );
        assert_eq!(
            runtime.set_variable("has_met_elder", ScenarioValue::Bool(false)),
            Ok(())
        );
        assert_eq!(runtime.complete_objective("meet_elder"), Ok(()));
        assert_eq!(
            runtime.objective_status("village", "meet_elder"),
            Ok(ObjectiveStatus::Completed)
        );
        assert_eq!(runtime.current_objective(), None);
        assert_eq!(int_value(&runtime, "gold"), 15);
        assert_eq!(runtime.item_count("map"), 1);
        assert_eq!(
            runtime.get_variable("quest_started"),
            Ok(&ScenarioValue::Bool(true))
        );
        assert_eq!(
            runtime.complete_objective("meet_elder").err(),
            Some(ScenarioRuntimeError::ObjectiveAlreadyCompleted {
                scene: "village".to_owned(),
                objective: "meet_elder".to_owned(),
            })
        );
        assert_eq!(int_value(&runtime, "gold"), 15);
        assert_eq!(runtime.item_count("map"), 1);
    }

    #[test]
    fn progress_scene_advances_end_and_log() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        assert_eq!(runtime.scene_available("forest"), Ok(true));
        assert_eq!(runtime.scene_available("camp"), Ok(true));
        assert_eq!(runtime.scene_available("village"), Ok(false));
        assert_eq!(
            runtime.scene_available("missing").err(),
            Some(ScenarioRuntimeError::UnknownScene("missing".to_owned()))
        );
        assert_eq!(runtime.advance_scene(), Ok(()));
        assert_eq!(runtime.current_scene(), "forest");
        assert_eq!(runtime.current_chapter(), "ch1");
        assert_eq!(runtime.current_objective(), Some("find_key"));
        assert_eq!(
            runtime.advance_scene_to("village").err(),
            Some(ScenarioRuntimeError::UnknownTransition {
                scene: "forest".to_owned(),
                target: "village".to_owned(),
            })
        );
        assert_eq!(
            runtime.complete_objective("find_key").err(),
            Some(ScenarioRuntimeError::ObjectiveUnavailable {
                scene: "forest".to_owned(),
                objective: "find_key".to_owned(),
            })
        );
        assert_eq!(runtime.set_variable("gold", ScenarioValue::Int(20)), Ok(()));
        assert_eq!(runtime.complete_objective("find_key"), Ok(()));
        assert_eq!(runtime.item_count("key"), 1);
        assert_eq!(
            runtime.objective_status("forest", "find_key"),
            Ok(ObjectiveStatus::Completed)
        );
        assert_eq!(runtime.advance_scene_to("camp"), Ok(()));
        assert_eq!(runtime.current_scene(), "camp");
        assert_eq!(runtime.current_chapter(), "ch2");
        assert_eq!(runtime.current_objective(), None);
        assert!(runtime.is_at_end());
        assert_eq!(
            runtime.advance_scene().err(),
            Some(ScenarioRuntimeError::NoNextScene("camp".to_owned()))
        );
        assert_eq!(runtime.apply_event("door.open"), Ok(()));
        assert_eq!(
            runtime.apply_event("bad\u{0007}name").err(),
            Some(ScenarioRuntimeError::InvalidName(
                "имя содержит управляющие символы".to_owned()
            ))
        );
        let log = runtime.log();
        assert!(log.iter().any(|entry| {
            entry.kind == RuntimeEventKind::SceneEntered && entry.name == "forest"
        }));
        assert!(log.iter().any(|entry| {
            entry.kind == RuntimeEventKind::ObjectiveCompleted && entry.name == "find_key"
        }));
        assert_eq!(
            log.last(),
            Some(&RuntimeLogEntry {
                kind: RuntimeEventKind::ExternalEvent,
                name: "door.open".to_owned(),
            })
        );
    }

    #[test]
    fn transactional_errors_do_not_mutate_state() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        let before = runtime.to_ogon_string();
        assert!(before.is_ok());

        assert_eq!(
            runtime.set_variable("ghost", ScenarioValue::Int(1)).err(),
            Some(ScenarioRuntimeError::UnknownVariable("ghost".to_owned()))
        );
        assert!(matches!(
            runtime
                .set_variable("gold", ScenarioValue::Bool(true))
                .err(),
            Some(ScenarioRuntimeError::VariableKindMismatch { .. })
        ));
        assert!(matches!(
            runtime
                .set_variable("gold", ScenarioValue::Int(i64::MAX))
                .err(),
            Some(ScenarioRuntimeError::IntegerOutOfSafeRange { .. })
        ));
        assert!(matches!(
            runtime
                .set_variable("player_name", ScenarioValue::Text("a\0b".to_owned()))
                .err(),
            Some(ScenarioRuntimeError::InvalidText(_))
        ));
        assert_eq!(
            runtime.complete_objective("ghost").err(),
            Some(ScenarioRuntimeError::UnknownObjective {
                scene: "village".to_owned(),
                objective: "ghost".to_owned(),
            })
        );
        assert_eq!(
            runtime.advance_scene_to("village").err(),
            Some(ScenarioRuntimeError::UnknownTransition {
                scene: "village".to_owned(),
                target: "village".to_owned(),
            })
        );
        assert_eq!(runtime.to_ogon_string(), before);

        assert_eq!(
            runtime.start_dialogue("missing").err(),
            Some(ScenarioRuntimeError::UnknownDialogue {
                scene: "village".to_owned(),
                dialogue: "missing".to_owned(),
            })
        );
        assert_eq!(runtime.start_dialogue("elder_talk"), Ok(()));
        assert_eq!(
            runtime.start_dialogue("elder_talk").err(),
            Some(ScenarioRuntimeError::DialogueAlreadyActive)
        );
        let active_before = runtime.to_ogon_string();
        assert_eq!(
            runtime.advance_scene().err(),
            Some(ScenarioRuntimeError::DialogueActive)
        );
        assert_eq!(
            runtime.complete_objective("meet_elder").err(),
            Some(ScenarioRuntimeError::DialogueActive)
        );
        assert_eq!(
            runtime.set_variable("gold", ScenarioValue::Int(99)).err(),
            Some(ScenarioRuntimeError::DialogueActive)
        );
        assert_eq!(
            runtime
                .set_objective_status("village", "meet_elder", ObjectiveStatus::Failed)
                .err(),
            Some(ScenarioRuntimeError::DialogueActive)
        );
        assert!(matches!(
            runtime.choose(0).err(),
            Some(ScenarioRuntimeError::Dialogue(
                DialogueError::NotLastPage { .. }
            ))
        ));
        assert_eq!(runtime.to_ogon_string(), active_before);
    }

    #[test]
    fn objective_take_item_failure_is_transactional() {
        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            if let Some(objective) = scene.objectives.first_mut() {
                objective.effects.insert(
                    0,
                    DialogueEffect::SetFlag {
                        name: "quest_started".to_owned(),
                        value: true,
                    },
                );
                objective.effects.push(DialogueEffect::TakeItem {
                    name: "missing".to_owned(),
                    count: 1,
                });
            }
        }
        let mut runtime = started(&doc);
        let before = runtime.to_ogon_string();
        assert_eq!(
            runtime.complete_objective("meet_elder").err(),
            Some(ScenarioRuntimeError::InsufficientItems {
                name: "missing".to_owned(),
                available: 0,
                required: 1,
            })
        );
        assert_eq!(
            runtime.get_variable("quest_started"),
            Ok(&ScenarioValue::Bool(false))
        );
        assert_eq!(int_value(&runtime, "gold"), 10);
        assert_eq!(runtime.item_count("map"), 0);
        assert_eq!(
            runtime.objective_status("village", "meet_elder"),
            Ok(ObjectiveStatus::Active)
        );
        assert_eq!(runtime.to_ogon_string(), before);
    }

    #[test]
    fn dialogue_flow_effects_choices_and_end() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        assert_eq!(
            runtime.advance_page().err(),
            Some(ScenarioRuntimeError::NoActiveDialogue)
        );
        assert_eq!(
            runtime.choose(0).err(),
            Some(ScenarioRuntimeError::NoActiveDialogue)
        );

        assert_eq!(runtime.start_dialogue("elder_talk"), Ok(()));
        assert_eq!(runtime.active_dialogue(), Some(("village", "elder_talk")));
        assert_eq!(runtime.current_dialogue_id(), Some("elder_talk"));
        assert_eq!(runtime.item_count("bread"), 1);
        assert_eq!(
            runtime
                .log()
                .first()
                .map(|entry| (&entry.kind, entry.name.as_str())),
            Some((&RuntimeEventKind::DialogueStarted, "elder_talk"))
        );
        assert!(runtime.log().iter().any(|entry| {
            entry.kind == RuntimeEventKind::EmittedEvent && entry.name == "sfx.hello"
        }));
        let view = runtime.dialogue_view();
        assert!(view.is_some());
        if let Some(view) = view {
            assert_eq!(view.node_id, "intro");
            assert_eq!(view.page_index, 0);
            assert_eq!(view.page_count, 2);
            assert_eq!(view.text, "Привет, путник.");
        }
        assert_eq!(
            runtime.choose(0).err(),
            Some(ScenarioRuntimeError::Dialogue(DialogueError::NotLastPage {
                page_index: 0,
                page_count: 2,
            }))
        );

        let step = runtime.advance_page();
        assert!(step.is_ok());
        if let Ok(step) = step {
            assert_eq!(step.outcome, DialogueOutcome::WaitingForChoice);
            assert!(step.events.is_empty());
        }
        let choices: Vec<(usize, bool)> = match runtime.dialogue_view() {
            Some(view) => view
                .choices
                .iter()
                .map(|choice| (choice.index, choice.available))
                .collect(),
            None => Vec::new(),
        };
        assert_eq!(choices, vec![(0, true), (1, false), (2, true)]);
        assert_eq!(
            runtime.choose(1).err(),
            Some(ScenarioRuntimeError::Dialogue(
                DialogueError::ChoiceUnavailable { index: 1 }
            ))
        );
        assert_eq!(
            runtime.choose(9).err(),
            Some(ScenarioRuntimeError::Dialogue(
                DialogueError::InvalidChoiceIndex { index: 9, count: 3 }
            ))
        );

        let step = runtime.choose(0);
        assert!(step.is_ok());
        if let Ok(step) = step {
            assert_eq!(step.outcome, DialogueOutcome::Continue);
            assert_eq!(step.events.len(), 1);
        }
        assert_eq!(
            runtime.get_variable("has_met_elder"),
            Ok(&ScenarioValue::Bool(true))
        );
        assert_eq!(int_value(&runtime, "gold"), 25);
        assert_eq!(runtime.current_dialogue_id(), Some("elder_talk"));
        if let Some(view) = runtime.dialogue_view() {
            assert_eq!(view.node_id, "accepted");
            assert_eq!(view.text, "Спасибо.");
        } else {
            panic!("expected active dialogue view");
        }
    }

    #[test]
    fn dialogue_end_variants() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        assert_eq!(runtime.start_dialogue("elder_talk"), Ok(()));
        assert!(runtime.advance_page().is_ok());
        assert!(runtime.choose(0).is_ok());
        let step = runtime.advance_page();
        assert!(step.is_ok());
        if let Ok(step) = step {
            assert_eq!(
                step.outcome,
                DialogueOutcome::Ended {
                    node: Some("accepted".to_owned())
                }
            );
        }
        assert_eq!(runtime.active_dialogue(), None);
        assert_eq!(
            runtime.advance_page().err(),
            Some(ScenarioRuntimeError::NoActiveDialogue)
        );
        assert_eq!(
            runtime.log().last(),
            Some(&RuntimeLogEntry {
                kind: RuntimeEventKind::DialogueEnded,
                name: "elder_talk".to_owned(),
            })
        );

        let mut only_leave = started(&doc);
        assert_eq!(only_leave.start_dialogue("elder_talk"), Ok(()));
        assert!(only_leave.advance_page().is_ok());
        let step = only_leave.choose(2);
        assert!(step.is_ok());
        if let Ok(step) = step {
            assert_eq!(
                step.outcome,
                DialogueOutcome::Ended {
                    node: Some("intro".to_owned())
                }
            );
        }
        assert_eq!(only_leave.active_dialogue(), None);
        assert_eq!(int_value(&only_leave, "gold"), 10);
    }

    #[test]
    fn conditions_and_text_variables_work() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        let condition = DialogueCondition::All(vec![
            DialogueCondition::Flag {
                name: "has_met_elder".to_owned(),
                value: Some(false),
            },
            DialogueCondition::Not(Box::new(DialogueCondition::Flag {
                name: "has_key".to_owned(),
                value: None,
            })),
            DialogueCondition::Any(vec![
                DialogueCondition::VarCompare {
                    name: "gold".to_owned(),
                    op: CompareOp::Eq,
                    value: 10,
                },
                DialogueCondition::HasItem {
                    name: "bread".to_owned(),
                    count: 1,
                },
            ]),
        ]);
        assert_eq!(runtime.evaluate_condition(&condition), Ok(true));
        assert_eq!(
            runtime
                .evaluate_condition(&DialogueCondition::Flag {
                    name: "ghost".to_owned(),
                    value: None,
                })
                .err(),
            Some(ScenarioRuntimeError::UnknownVariable("ghost".to_owned()))
        );

        assert_eq!(
            runtime.set_variable("player_name", ScenarioValue::Text("Иван".to_owned())),
            Ok(())
        );
        assert_eq!(
            runtime.get_variable("player_name"),
            Ok(&ScenarioValue::Text("Иван".to_owned()))
        );
        assert!(matches!(
            runtime
                .set_variable("player_name", ScenarioValue::Text(String::new()))
                .err(),
            Some(ScenarioRuntimeError::InvalidText(_))
        ));
        assert_eq!(
            runtime.get_variable("ghost").err(),
            Some(ScenarioRuntimeError::UnknownVariable("ghost".to_owned()))
        );

        assert_eq!(runtime.start_dialogue("elder_talk"), Ok(()));
        assert_eq!(runtime.evaluate_condition(&condition), Ok(true));
        assert!(runtime.advance_page().is_ok());
        assert!(runtime.choose(0).is_ok());
        assert!(runtime.advance_page().is_ok());
        assert_eq!(runtime.active_dialogue(), None);
        assert_eq!(
            runtime.objective_available("village", "meet_elder"),
            Ok(false)
        );
        assert_eq!(runtime.evaluate_condition(&condition), Ok(false));
        assert_eq!(
            runtime.objective_available("village", "ghost").err(),
            Some(ScenarioRuntimeError::UnknownObjective {
                scene: "village".to_owned(),
                objective: "ghost".to_owned(),
            })
        );
    }

    #[test]
    fn set_objective_status_transitions_and_refresh() {
        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.objectives.push(ScenarioObjective {
                id: "second".to_owned(),
                text: loc("Вторая цель", "Second"),
                condition: None,
                effects: vec![DialogueEffect::EmitEvent {
                    name: "second.done".to_owned(),
                }],
            });
        }
        let mut runtime = started(&doc);
        assert_eq!(runtime.current_objective(), Some("meet_elder"));
        assert_eq!(
            runtime.set_objective_status("village", "meet_elder", ObjectiveStatus::Failed),
            Ok(())
        );
        assert_eq!(
            runtime.objective_status("village", "meet_elder"),
            Ok(ObjectiveStatus::Failed)
        );
        assert_eq!(runtime.current_objective(), Some("second"));
        assert_eq!(
            runtime.complete_objective("meet_elder").err(),
            Some(ScenarioRuntimeError::ObjectiveFailed {
                scene: "village".to_owned(),
                objective: "meet_elder".to_owned(),
            })
        );
        assert_eq!(
            runtime
                .set_objective_status("village", "meet_elder", ObjectiveStatus::Completed)
                .err(),
            Some(ScenarioRuntimeError::ObjectiveFailed {
                scene: "village".to_owned(),
                objective: "meet_elder".to_owned(),
            })
        );
        assert_eq!(
            runtime.set_objective_status("village", "meet_elder", ObjectiveStatus::Pending),
            Ok(())
        );
        assert_eq!(runtime.current_objective(), Some("second"));
        assert_eq!(
            runtime.set_objective_status("village", "meet_elder", ObjectiveStatus::Active),
            Ok(())
        );
        assert_eq!(runtime.current_objective(), Some("meet_elder"));
        assert_eq!(
            runtime.set_objective_status("village", "meet_elder", ObjectiveStatus::Pending),
            Ok(())
        );
        assert_eq!(runtime.current_objective(), Some("second"));
        assert_eq!(runtime.complete_objective("second"), Ok(()));
        assert_eq!(runtime.current_objective(), Some("meet_elder"));
        assert_eq!(
            runtime
                .set_objective_status("village", "second", ObjectiveStatus::Active)
                .err(),
            Some(ScenarioRuntimeError::ObjectiveAlreadyCompleted {
                scene: "village".to_owned(),
                objective: "second".to_owned(),
            })
        );
        assert!(runtime.log().iter().any(|entry| {
            entry.kind == RuntimeEventKind::EmittedEvent && entry.name == "second.done"
        }));
    }

    fn run_script(doc: &ScenarioDocument) -> Option<StoryRuntime> {
        let mut runtime = StoryRuntime::new(doc, RuntimeInitialState::default()).ok()?;
        runtime.apply_event("boot").ok()?;
        runtime.complete_objective("meet_elder").ok()?;
        runtime.start_dialogue("elder_talk").ok()?;
        runtime.advance_page().ok()?;
        runtime.choose(0).ok()?;
        runtime.advance_page().ok()?;
        runtime.advance_scene().ok()?;
        runtime.set_variable("gold", ScenarioValue::Int(50)).ok()?;
        runtime.complete_objective("find_key").ok()?;
        runtime.advance_scene_to("camp").ok()?;
        runtime.apply_event("fin").ok()?;
        Some(runtime)
    }

    #[test]
    fn deterministic_repeated_run() {
        let doc = sample_document();
        let first = run_script(&doc);
        let second = run_script(&doc);
        assert!(first.is_some());
        assert!(second.is_some());
        if let (Some(first), Some(second)) = (first, second) {
            assert_eq!(first.log(), second.log());
            assert_eq!(first.variables(), second.variables());
            assert_eq!(first.items(), second.items());
            assert_eq!(first.to_ogon_string(), second.to_ogon_string());
            assert_eq!(
                Some(first.to_ogon_string()),
                run_script(&doc).map(|runtime| runtime.to_ogon_string())
            );
        }
    }

    #[test]
    fn ogon_roundtrip_mid_scenario_and_continue() {
        let doc = sample_document();
        let mut original = started(&doc);
        assert_eq!(original.complete_objective("meet_elder"), Ok(()));
        assert_eq!(original.apply_event("start"), Ok(()));
        assert_eq!(
            original.set_variable("player_name", ScenarioValue::Text("Иван".to_owned())),
            Ok(())
        );
        let save = save_required(&original);
        assert!(!save.trim_start().starts_with('{'));
        let mut restored = restore_required(&doc, &save);
        assert_eq!(restored.current_scene(), original.current_scene());
        assert_eq!(restored.current_chapter(), original.current_chapter());
        assert_eq!(restored.current_objective(), original.current_objective());
        assert_eq!(restored.variables(), original.variables());
        assert_eq!(restored.items(), original.items());
        assert_eq!(restored.log(), original.log());
        assert_eq!(
            restored.objective_status("village", "meet_elder"),
            original.objective_status("village", "meet_elder")
        );
        assert_eq!(restored.to_ogon_string().ok(), Some(save.clone()));

        assert_eq!(original.advance_scene(), Ok(()));
        assert_eq!(restored.advance_scene(), Ok(()));
        assert_eq!(
            original.set_variable("gold", ScenarioValue::Int(30)),
            Ok(())
        );
        assert_eq!(
            restored.set_variable("gold", ScenarioValue::Int(30)),
            Ok(())
        );
        assert_eq!(original.complete_objective("find_key"), Ok(()));
        assert_eq!(restored.complete_objective("find_key"), Ok(()));
        assert_eq!(original.apply_event("continued"), Ok(()));
        assert_eq!(restored.apply_event("continued"), Ok(()));
        assert_eq!(original.to_ogon_string(), restored.to_ogon_string());
        assert_eq!(original.active_dialogue(), None);
        assert_eq!(restored.active_dialogue(), None);
    }

    #[test]
    fn ogon_roundtrip_mid_dialogue_and_continue() {
        let doc = sample_document();
        let mut original = started(&doc);
        assert_eq!(original.start_dialogue("elder_talk"), Ok(()));
        let initial_save = save_required(&original);
        let initial_restored = restore_required(&doc, &initial_save);
        assert_eq!(save_required(&initial_restored), initial_save);
        assert_eq!(initial_restored.dialogue_view(), original.dialogue_view());

        assert!(original.advance_page().is_ok());
        let mid_save = save_required(&original);
        let mut restored = restore_required(&doc, &mid_save);
        assert_eq!(restored.active_dialogue(), Some(("village", "elder_talk")));
        assert_eq!(restored.current_scene(), "village");
        assert_eq!(restored.dialogue_view(), original.dialogue_view());
        assert_eq!(restored.item_count("bread"), 1);
        assert_eq!(save_required(&restored), mid_save);

        let original_step = original.choose(0);
        let restored_step = restored.choose(0);
        assert_eq!(original_step.is_ok(), restored_step.is_ok());
        assert!(original.choose(0).is_err());
        assert_eq!(save_required(&original), save_required(&restored));
        let after_choice = save_required(&original);
        let restored_again = restore_required(&doc, &after_choice);
        assert_eq!(restored_again.dialogue_view(), original.dialogue_view());
        assert_eq!(save_required(&restored_again), after_choice);

        assert!(original.advance_page().is_ok());
        assert!(restored.advance_page().is_ok());
        assert_eq!(original.active_dialogue(), None);
        assert_eq!(restored.active_dialogue(), None);
        assert_eq!(save_required(&original), save_required(&restored));
        assert_eq!(
            original.advance_scene().map_err(|error| error.to_string()),
            restored.advance_scene().map_err(|error| error.to_string())
        );
        assert_eq!(save_required(&original), save_required(&restored));
    }

    fn save_required(runtime: &StoryRuntime) -> String {
        runtime
            .to_ogon_string()
            .unwrap_or_else(|error| panic!("save failed: {error}"))
    }

    fn restore_required(doc: &ScenarioDocument, text: &str) -> StoryRuntime {
        StoryRuntime::from_ogon_str(doc, text)
            .unwrap_or_else(|error| panic!("restore failed: {error}"))
    }

    fn parsed_save_required(runtime: &StoryRuntime) -> OgonDocument {
        let text = save_required(runtime);
        OgonDocument::parse(&text).unwrap_or_else(|error| panic!("parse failed: {error}"))
    }

    fn root_attrs_mut(doc: &mut OgonDocument) -> Option<&mut BTreeMap<String, OgonValue>> {
        doc.graph.nodes.get_mut(0).map(|node| &mut node.attributes)
    }

    #[test]
    fn ogon_rejects_json_and_metadata_tampering() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        assert!(runtime.complete_objective("meet_elder").is_ok());
        assert!(matches!(
            StoryRuntime::from_ogon_str(&doc, "{\"version\":1}"),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));
        assert!(matches!(
            StoryRuntime::from_ogon_str(&doc, "not valid {\n"),
            Err(ScenarioRuntimeError::Ogon(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        parsed.metadata.custom.insert(
            STORY_RUNTIME_OGON_FORMAT_META_KEY.to_owned(),
            "bad.format".to_owned(),
        );
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonMetadata(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        parsed.metadata.custom.insert(
            STORY_RUNTIME_OGON_SCHEMA_META_KEY.to_owned(),
            "2".to_owned(),
        );
        assert_eq!(
            StoryRuntime::from_ogon(&doc, &parsed).err(),
            Some(ScenarioRuntimeError::UnsupportedVersion(2))
        );

        let mut parsed = parsed_save_required(&runtime);
        parsed
            .metadata
            .custom
            .insert("extra".to_owned(), "x".to_owned());
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonMetadata(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            attrs.insert("version".to_owned(), OgonValue::Int(2));
        }
        assert_eq!(
            StoryRuntime::from_ogon(&doc, &parsed).err(),
            Some(ScenarioRuntimeError::UnsupportedVersion(2))
        );

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            attrs.insert("unknown".to_owned(), OgonValue::Int(1));
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));
    }

    #[test]
    fn ogon_rejects_scenario_mismatch_and_bad_references() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        assert!(runtime.set_variable("gold", ScenarioValue::Int(42)).is_ok());
        let other_doc = {
            let mut other = sample_document();
            other.title = loc("Другая", "Other");
            other
        };
        let save = runtime.to_ogon_string();
        assert!(save.is_ok());
        if let Ok(text) = save {
            assert!(matches!(
                StoryRuntime::from_ogon_str(&other_doc, &text),
                Err(ScenarioRuntimeError::IncompatibleScenario { .. })
            ));
        }

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            attrs.insert(
                "scenario_fingerprint".to_owned(),
                OgonValue::String("0000000000000000".to_owned()),
            );
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::IncompatibleScenario { .. })
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            attrs.insert(
                "current_scene".to_owned(),
                OgonValue::String("ghost".to_owned()),
            );
        }
        assert_eq!(
            StoryRuntime::from_ogon(&doc, &parsed).err(),
            Some(ScenarioRuntimeError::UnknownScene("ghost".to_owned()))
        );

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            attrs.insert(
                "current_chapter".to_owned(),
                OgonValue::String("ch2".to_owned()),
            );
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            attrs.insert(
                "current_objective".to_owned(),
                OgonValue::String("ghost".to_owned()),
            );
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::UnknownObjective { .. })
        ));
    }

    #[test]
    fn ogon_rejects_bad_variables_items_and_log() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        assert!(runtime.complete_objective("meet_elder").is_ok());
        assert!(runtime.apply_event("e1").is_ok());

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            if let Some(OgonValue::Array(vars)) = attrs.get_mut("variables") {
                if let Some(OgonValue::Object(entry)) = vars.get_mut(0) {
                    entry.insert("value".to_owned(), OgonValue::Float(f64::NAN));
                }
            }
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            if let Some(OgonValue::Array(vars)) = attrs.get_mut("variables") {
                vars.truncate(1);
            }
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            if let Some(OgonValue::Array(vars)) = attrs.get_mut("variables") {
                if let Some(OgonValue::Object(entry)) = vars.get_mut(0) {
                    entry.insert("name".to_owned(), OgonValue::String("ghost".to_owned()));
                }
            }
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::UnknownVariable(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            if let Some(OgonValue::Array(items)) = attrs.get_mut("items") {
                if let Some(OgonValue::Object(first)) = items.first().cloned() {
                    items.push(OgonValue::Object(first));
                }
            }
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            if let Some(OgonValue::Array(log)) = attrs.get_mut("log") {
                if let Some(OgonValue::Object(entry)) = log.get_mut(0) {
                    entry.insert("kind".to_owned(), OgonValue::String("weird".to_owned()));
                }
            }
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));
    }

    #[test]
    fn ogon_rejects_bad_active_dialogue_snapshots_and_replay() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        assert!(runtime.start_dialogue("elder_talk").is_ok());
        assert!(runtime.advance_page().is_ok());

        for tamper in 0..4 {
            let mut parsed = parsed_save_required(&runtime);
            if let Some(attrs) = root_attrs_mut(&mut parsed) {
                if let Some(OgonValue::Object(active)) = attrs.get_mut("active_dialogue") {
                    match tamper {
                        0 => {
                            active
                                .insert("scene".to_owned(), OgonValue::String("forest".to_owned()));
                        }
                        1 => {
                            if let Some(OgonValue::Object(snapshot)) = active.get_mut("snapshot") {
                                snapshot.insert("page_index".to_owned(), OgonValue::Int(0));
                            }
                        }
                        2 => {
                            if let Some(OgonValue::Array(actions)) = active.get_mut("actions") {
                                let mut act = BTreeMap::new();
                                act.insert(
                                    "type".to_owned(),
                                    OgonValue::String("choose".to_owned()),
                                );
                                act.insert("index".to_owned(), OgonValue::Int(99));
                                actions.push(OgonValue::Object(act));
                            }
                        }
                        3 => {
                            if let Some(OgonValue::Object(snapshot)) = active.get_mut("snapshot") {
                                if let Some(OgonValue::Array(vars)) = snapshot.get_mut("vars") {
                                    if let Some(OgonValue::Object(entry)) = vars.first_mut() {
                                        entry.insert("value".to_owned(), OgonValue::Int(999));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let result = StoryRuntime::from_ogon(&doc, &parsed);
            assert!(
                result.is_err(),
                "tamper variant {tamper} must be rejected: {result:?}"
            );
            if tamper == 0 {
                assert!(matches!(
                    result,
                    Err(ScenarioRuntimeError::InvalidOgonStructure(_))
                ));
            } else {
                assert!(matches!(result, Err(ScenarioRuntimeError::InvalidState(_))));
            }
        }
    }

    #[test]
    fn ogon_rejects_structural_tampering_and_limits() {
        let doc = sample_document();
        let mut runtime = started(&doc);
        for index in 0..(MAX_RUNTIME_EVENT_LOG + 3) {
            assert!(runtime.apply_event(&format!("evt.{index}")).is_ok());
        }
        assert_eq!(runtime.log().len(), MAX_RUNTIME_EVENT_LOG);
        assert_eq!(runtime.log()[0].name, "evt.3");
        let last_name = runtime.log().last().map(|entry| entry.name.clone());
        assert_eq!(
            last_name,
            Some(format!("evt.{}", MAX_RUNTIME_EVENT_LOG + 2))
        );

        let mut parsed = parsed_save_required(&runtime);
        if let Some(attrs) = root_attrs_mut(&mut parsed) {
            if let Some(OgonValue::Array(log)) = attrs.get_mut("log") {
                let mut extra = BTreeMap::new();
                extra.insert(
                    "kind".to_owned(),
                    OgonValue::String("external_event".to_owned()),
                );
                extra.insert("name".to_owned(), OgonValue::String("extra".to_owned()));
                log.push(OgonValue::Object(extra));
            }
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::LimitExceeded { .. })
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(node) = parsed.graph.nodes.get_mut(0) {
            node.type_name = "Other".to_owned();
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(node) = parsed.graph.nodes.get_mut(0) {
            node.tags.push("tag".to_owned());
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));

        let mut parsed = parsed_save_required(&runtime);
        if let Some(node) = parsed.graph.nodes.first().cloned() {
            parsed.graph.nodes.push(node);
        }
        assert!(matches!(
            StoryRuntime::from_ogon(&doc, &parsed),
            Err(ScenarioRuntimeError::InvalidOgonStructure(_))
        ));
    }

    #[test]
    fn ogon_roundtrip_after_dialogue_end_and_initial_overrides() {
        let doc = sample_document();
        let initial = RuntimeInitialState {
            scene: Some("village".to_owned()),
            current_objective: None,
            variables: {
                let mut map = BTreeMap::new();
                map.insert("gold".to_owned(), ScenarioValue::Int(30));
                map.insert("has_key".to_owned(), ScenarioValue::Bool(true));
                map
            },
            objective_statuses: Vec::new(),
        };
        let mut runtime = match StoryRuntime::new(&doc, initial) {
            Ok(runtime) => runtime,
            Err(error) => panic!("unexpected error: {error}"),
        };
        assert_eq!(int_value(&runtime, "gold"), 30);
        assert_eq!(
            runtime.get_variable("has_key"),
            Ok(&ScenarioValue::Bool(true))
        );
        assert!(runtime.start_dialogue("elder_talk").is_ok());
        assert!(runtime.advance_page().is_ok());
        let secret_step = runtime.choose(1);
        assert!(secret_step.is_ok());
        if let Ok(step) = secret_step {
            assert_eq!(step.outcome, DialogueOutcome::Continue);
        }
        assert!(runtime.log().iter().any(|entry| {
            entry.kind == RuntimeEventKind::EmittedEvent && entry.name == "secret.shown"
        }));
        assert!(runtime.advance_page().is_ok());
        assert_eq!(runtime.active_dialogue(), None);
        let saved = runtime.to_ogon_string();
        assert!(saved.is_ok());
        if let Ok(text) = saved {
            let restored = StoryRuntime::from_ogon_str(&doc, &text);
            assert!(restored.is_ok());
            if let Ok(restored) = restored {
                assert_eq!(restored.active_dialogue(), None);
                assert_eq!(restored.to_ogon_string().ok(), Some(text));
                assert_eq!(restored.current_scene(), "village");
            }
        }
    }
}
