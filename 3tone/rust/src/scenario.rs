//! Scenario document model for writers: chapters, scenes, objectives, variables, and dialogues.
//!
//! This module sits on top of [`crate::dialogue`] and provides a production-grade, validated
//! authoring document for narrative content. A [`ScenarioDocument`](crate::scenario::ScenarioDocument) is a deterministic, read-only
//! data model after validation: it does not own rendering, audio, persistence, or runtime game
//! state. Runtime progression/state machines are separate concerns; this module defines the
//! authored source of truth.
//!
//! # Model
//!
//! - [`ScenarioDocument`](crate::scenario::ScenarioDocument) contains chapters, a scene map, global variables, and a start scene.
//! - [`ScenarioChapter`](crate::scenario::ScenarioChapter) orders scene ids into a narrative chapter.
//! - [`ScenarioScene`](crate::scenario::ScenarioScene) contains localized title/summary, optional location binding, objectives,
//!   dialogues, notes, and optional branching `next_scenes` references.
//! - [`ScenarioObjective`](crate::scenario::ScenarioObjective) is a writer-facing goal with optional [`DialogueCondition`](crate::dialogue::DialogueCondition) and
//!   [`DialogueEffect`](crate::dialogue::DialogueEffect) reused from the dialogue module.
//! - [`ScenarioDialogue`](crate::scenario::ScenarioDialogue) wraps a validated [`DialogueGraph`](crate::dialogue::DialogueGraph) under a stable scene-local id.
//! - [`ScenarioVariable`](crate::scenario::ScenarioVariable) declares typed global scenario variables with an initial value.
//!
//! # Invariants and validation
//!
//! [`ScenarioDocument::validate`](crate::scenario::ScenarioDocument::validate) is transactional/read-only: it never mutates the document and
//! either returns `Ok(())` or a typed [`ScenarioError`](crate::scenario::ScenarioError)(crate::scenario::ScenarioError). Validation enforces:
//!
//! - supported schema version ([`SCENARIO_SCHEMA_VERSION`](crate::scenario::SCENARIO_SCHEMA_VERSION));
//! - non-empty/length/NUL limits for ids and text;
//! - id format `[A-Za-z0-9_.-]` for chapters, scenes, objectives, dialogues, variables, and
//!   scene transition references;
//! - unique chapter ids, unique scene ids, unique objective ids within a scene, unique dialogue
//!   ids within a scene, unique variable names;
//! - chapter scene references exist, are not duplicated in a chapter, and every scene belongs to
//!   exactly one chapter (no orphan scenes, no scene listed twice across the document);
//! - `start_scene` is present and references an existing scene;
//! - `next_scenes` references exist and are unique within a scene;
//! - dialogue graphs pass [`crate::dialogue::DialogueGraph::validate`];
//! - objective conditions/effects pass dialogue validation rules;
//! - variable initial value matches declared kind and text values respect limits.
//!
//! Reachability is exposed as a query ([`ScenarioDocument::unreachable_scenes`](crate::scenario::ScenarioDocument::unreachable_scenes)) using
//! `start_scene` and scene `next_scenes` edges. It is not a validation error because chapter
//! ordering may represent linear narrative while `next_scenes` represents optional branching.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use crate::dialogue::{
    CompareOp, DialogueChoice, DialogueCondition, DialogueEffect, DialogueError, DialogueGraph,
    DialogueNode, DialogueState,
};
use crate::ogon::{OgonDocument, OgonError, OgonGraph, OgonMetadata, OgonNode, OgonValue};

/// JSON/schema version understood by this scenario model.
pub const SCENARIO_SCHEMA_VERSION: u32 = 1;

/// Maximum number of chapters in a scenario document.
pub const MAX_CHAPTERS: usize = 256;
/// Maximum number of scenes in a scenario document.
pub const MAX_SCENES: usize = 4096;
/// Maximum number of objectives in one scene.
pub const MAX_OBJECTIVES_PER_SCENE: usize = 128;
/// Maximum number of dialogues in one scene.
pub const MAX_DIALOGUES_PER_SCENE: usize = 64;
/// Maximum number of global variables in a scenario document.
pub const MAX_VARIABLES: usize = 4096;
/// Maximum number of Unicode scalar values in scenario text fields (title/summary/notes/description/text value).
pub const MAX_SCENARIO_TEXT_CHARS: usize = 8192;
/// Maximum number of Unicode scalar values in ids/names/author/location references.
pub const MAX_NAME_CHARS: usize = 128;

/// Canonical OGON format id for scenario documents.
pub const SCENARIO_OGON_FORMAT: &str = "3tone.scenario";
/// Metadata key storing scenario schema version in OGON documents.
pub const SCENARIO_OGON_SCHEMA_META_KEY: &str = "schema";
/// Metadata key storing scenario format id in OGON documents.
pub const SCENARIO_OGON_FORMAT_META_KEY: &str = "format";
/// Fixed node id used for the root scenario OGON node.
const SCENARIO_OGON_ROOT_ID: &str = "scenario";

/// Largest integer that round-trips exactly through the shared `f64` JSON number layer.
const MAX_SAFE_JSON_INTEGER: i64 = 9_007_199_254_740_991;

/// Localized authoring text with Russian and English variants.
///
/// Validation rules:
/// - neither field may contain NUL;
/// - each field is at most [`MAX_SCENARIO_TEXT_CHARS`] Unicode scalar values;
/// - at least one of `ru` or `en` must be non-empty.
///   This keeps authoring flexible (a draft may start in one language) while rejecting fully empty
///   localized records for titles/objectives.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LocalizedText {
    /// Russian text variant.
    pub ru: String,
    /// English text variant.
    pub en: String,
}

impl LocalizedText {
    /// Create a localized text value.
    #[must_use]
    pub fn new(ru: impl Into<String>, en: impl Into<String>) -> Self {
        Self {
            ru: ru.into(),
            en: en.into(),
        }
    }

    /// Returns `true` when both language variants are empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ru.is_empty() && self.en.is_empty()
    }

    /// Validate localized text against NUL/length/non-empty rules.
    pub fn validate(&self, context: &str) -> Result<(), ScenarioError> {
        validate_text_field(&self.ru, &format!("{context}.ru"))?;
        validate_text_field(&self.en, &format!("{context}.en"))?;
        if self.is_empty() {
            return Err(ScenarioError::InvalidText(format!(
                "{context}: хотя бы один языковой вариант должен быть непустым"
            )));
        }
        Ok(())
    }
}

/// Typed scalar value used by scenario variables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ScenarioValue {
    /// Boolean value.
    Bool(bool),
    /// Integer value in the exact JSON-safe integer range.
    Int(i64),
    /// Text value (NUL-free, length-limited).
    Text(String),
}

/// Declared kind of a scenario variable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScenarioVariableKind {
    /// Boolean variable.
    Bool,
    /// Integer variable.
    Int,
    /// Text variable.
    Text,
}

impl ScenarioVariableKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Text => "text",
        }
    }
}

/// Global scenario variable declaration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioVariable {
    /// Variable kind.
    pub kind: ScenarioVariableKind,
    /// Initial value; must match `kind`.
    pub initial: ScenarioValue,
    /// Optional author-facing description.
    pub description: Option<String>,
}

impl ScenarioVariable {
    /// Validate kind/initial value compatibility and text constraints.
    pub fn validate(&self, name: &str) -> Result<(), ScenarioError> {
        validate_name(name, "имя переменной сценария")?;
        if let Some(description) = &self.description {
            validate_non_empty_text(description, &format!("описание переменной '{name}'"))?;
        }
        match (&self.kind, &self.initial) {
            (ScenarioVariableKind::Bool, ScenarioValue::Bool(_)) => Ok(()),
            (ScenarioVariableKind::Int, ScenarioValue::Int(value)) => {
                validate_safe_integer(*value, &format!("начальное значение переменной '{name}'"))
            }
            (ScenarioVariableKind::Text, ScenarioValue::Text(value)) => {
                validate_non_empty_text(value, &format!("начальное значение переменной '{name}'"))
            }
            (kind, initial) => Err(ScenarioError::VariableKindMismatch {
                name: name.to_owned(),
                expected: kind.as_str().to_owned(),
                actual: value_kind_name(initial).to_owned(),
            }),
        }
    }
}

fn value_kind_name(value: &ScenarioValue) -> &'static str {
    match value {
        ScenarioValue::Bool(_) => "bool",
        ScenarioValue::Int(_) => "int",
        ScenarioValue::Text(_) => "text",
    }
}

/// Writer-facing objective within a scene.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioObjective {
    /// Stable objective id, unique within a scene.
    pub id: String,
    /// Localized objective text.
    pub text: LocalizedText,
    /// Optional condition reused from the dialogue condition model.
    pub condition: Option<DialogueCondition>,
    /// Effects applied by the game/runtime when the objective is completed/activated by authored logic.
    pub effects: Vec<DialogueEffect>,
}

/// Dialogue entry within a scene.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioDialogue {
    /// Stable dialogue id, unique within a scene.
    pub id: String,
    /// Optional localized title shown to writers.
    pub title: Option<LocalizedText>,
    /// Dialogue graph payload validated by [`DialogueGraph::validate`].
    pub graph: DialogueGraph,
}

/// Scene in a scenario chapter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioScene {
    /// Stable scene id, unique within the document.
    pub id: String,
    /// Localized scene title.
    pub title: LocalizedText,
    /// Optional short summary.
    pub summary: Option<String>,
    /// Optional location/object binding id.
    pub location: Option<String>,
    /// Objectives in authoring order.
    pub objectives: Vec<ScenarioObjective>,
    /// Dialogues in authoring order.
    pub dialogues: Vec<ScenarioDialogue>,
    /// Optional author notes.
    pub notes: Option<String>,
    /// Optional branching/transition references to other scene ids.
    ///
    /// This field makes scene flow explicit and queryable (`unreachable_scenes` uses it).
    /// It does not replace chapter ordering.
    pub next_scenes: Vec<String>,
}

/// Chapter grouping scene ids in narrative order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioChapter {
    /// Stable chapter id, unique within the document.
    pub id: String,
    /// Localized chapter title.
    pub title: LocalizedText,
    /// Optional chapter summary.
    pub summary: Option<String>,
    /// Scene ids in chapter order. Each scene must exist and belong to exactly one chapter.
    pub scenes: Vec<String>,
}

/// Root scenario document.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScenarioDocument {
    /// Schema version; must equal [`SCENARIO_SCHEMA_VERSION`].
    pub version: u32,
    /// Localized scenario title.
    pub title: LocalizedText,
    /// Optional author name.
    pub author: Option<String>,
    /// Optional scenario description.
    pub description: Option<String>,
    /// Chapters in document order.
    pub chapters: Vec<ScenarioChapter>,
    /// Scenes by id. `BTreeMap` keeps deterministic order.
    pub scenes: BTreeMap<String, ScenarioScene>,
    /// Global variables by name. `BTreeMap` keeps deterministic order.
    pub variables: BTreeMap<String, ScenarioVariable>,
    /// Required start scene id.
    pub start_scene: Option<String>,
}

/// Typed validation/query error for scenario documents.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ScenarioError {
    /// Document schema version is not supported.
    UnsupportedVersion(u32),
    /// Required value is empty.
    EmptyValue(String),
    /// Text is invalid (NUL, length, format).
    InvalidText(String),
    /// Id/name format is invalid.
    InvalidId(String),
    /// A numeric limit was exceeded.
    LimitExceeded {
        /// What exceeded the limit.
        context: String,
        /// Observed value.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// Duplicate chapter id.
    DuplicateChapter(String),
    /// Duplicate scene id.
    DuplicateScene(String),
    /// Duplicate objective id within a scene.
    DuplicateObjective {
        /// Scene id.
        scene: String,
        /// Objective id.
        objective: String,
    },
    /// Duplicate dialogue id within a scene.
    DuplicateDialogue {
        /// Scene id.
        scene: String,
        /// Dialogue id.
        dialogue: String,
    },
    /// Duplicate variable name.
    DuplicateVariable(String),
    /// Chapter references an unknown scene.
    UnknownSceneReference {
        /// Chapter id.
        chapter: String,
        /// Missing scene id.
        scene: String,
    },
    /// Scene transition references an unknown scene.
    UnknownNextSceneReference {
        /// Scene id.
        scene: String,
        /// Missing target scene id.
        next: String,
    },
    /// A scene is referenced more than once in a chapter.
    DuplicateSceneReference {
        /// Chapter id.
        chapter: String,
        /// Duplicated scene id.
        scene: String,
    },
    /// A scene is referenced by more than one chapter.
    SceneAssignedMultipleTimes {
        /// Scene id.
        scene: String,
        /// First chapter id.
        first_chapter: String,
        /// Second chapter id.
        second_chapter: String,
    },
    /// A scene exists but is not listed in any chapter.
    OrphanScene(String),
    /// A chapter has no scenes.
    EmptyChapter(String),
    /// Document has no chapters.
    EmptyChapters,
    /// Document has no scenes.
    EmptyScenes,
    /// `start_scene` is missing.
    MissingStartScene,
    /// `start_scene` references an unknown scene.
    UnknownStartScene(String),
    /// Dialogue graph validation failed.
    InvalidDialogue {
        /// Scene id.
        scene: String,
        /// Dialogue id.
        dialogue: String,
        /// Underlying dialogue error.
        source: DialogueError,
    },
    /// Objective condition is invalid.
    InvalidObjectiveCondition {
        /// Scene id.
        scene: String,
        /// Objective id.
        objective: String,
        /// Validation message.
        message: String,
    },
    /// Objective effect is invalid.
    InvalidObjectiveEffect {
        /// Scene id.
        scene: String,
        /// Objective id.
        objective: String,
        /// Validation message.
        message: String,
    },
    /// Variable initial value does not match its declared kind.
    VariableKindMismatch {
        /// Variable name.
        name: String,
        /// Expected kind.
        expected: String,
        /// Actual value kind.
        actual: String,
    },
    /// Integer value is outside the exact JSON-safe range.
    IntegerOutOfSafeRange {
        /// Value context.
        context: String,
        /// Rejected value.
        value: i64,
    },
    /// OGON parser/serializer error.
    Ogon(OgonError),
    /// OGON document metadata is missing or invalid for a scenario.
    InvalidOgonMetadata(String),
    /// OGON document structure is invalid for a scenario.
    InvalidOgonStructure(String),
}

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(version) => {
                write!(f, "неподдерживаемая версия схемы сценария {version}")
            }
            Self::EmptyValue(context) => write!(f, "пустое значение: {context}"),
            Self::InvalidText(message) => write!(f, "недопустимый текст сценария: {message}"),
            Self::InvalidId(message) => write!(f, "недопустимый идентификатор сценария: {message}"),
            Self::LimitExceeded {
                context,
                count,
                limit,
            } => write!(f, "превышен лимит {context}: {count} > {limit}"),
            Self::DuplicateChapter(id) => write!(f, "повторяющийся ID главы сценария {id:?}"),
            Self::DuplicateScene(id) => write!(f, "повторяющийся ID сцены сценария {id:?}"),
            Self::DuplicateObjective { scene, objective } => write!(
                f,
                "повторяющийся ID цели {objective:?} в сцене сценария {scene:?}"
            ),
            Self::DuplicateDialogue { scene, dialogue } => write!(
                f,
                "повторяющийся ID диалога {dialogue:?} в сцене сценария {scene:?}"
            ),
            Self::DuplicateVariable(name) => {
                write!(f, "повторяющееся имя переменной сценария {name:?}")
            }
            Self::UnknownSceneReference { chapter, scene } => write!(
                f,
                "глава сценария {chapter:?} ссылается на неизвестную сцену {scene:?}"
            ),
            Self::UnknownNextSceneReference { scene, next } => write!(
                f,
                "сцена сценария {scene:?} ссылается на неизвестную следующую сцену {next:?}"
            ),
            Self::DuplicateSceneReference { chapter, scene } => write!(
                f,
                "глава сценария {chapter:?} содержит дублирующуюся ссылку на сцену {scene:?}"
            ),
            Self::SceneAssignedMultipleTimes {
                scene,
                first_chapter,
                second_chapter,
            } => write!(
                f,
                "сцена сценария {scene:?} назначена более чем одной главе: {first_chapter:?} и {second_chapter:?}"
            ),
            Self::OrphanScene(scene) => write!(
                f,
                "сцена сценария {scene:?} не входит ни в одну главу"
            ),
            Self::EmptyChapter(chapter) => {
                write!(f, "глава сценария {chapter:?} не содержит сцен")
            }
            Self::EmptyChapters => f.write_str("сценарий должен содержать хотя бы одну главу"),
            Self::EmptyScenes => f.write_str("сценарий должен содержать хотя бы одну сцену"),
            Self::MissingStartScene => f.write_str("сценарий требует явную стартовую сцену"),
            Self::UnknownStartScene(scene) => {
                write!(f, "неизвестная стартовая сцена сценария {scene:?}")
            }
            Self::InvalidDialogue {
                scene,
                dialogue,
                source,
            } => write!(
                f,
                "недопустимый диалог {dialogue:?} в сцене сценария {scene:?}: {source}"
            ),
            Self::InvalidObjectiveCondition {
                scene,
                objective,
                message,
            } => write!(
                f,
                "недопустимое условие цели {objective:?} в сцене сценария {scene:?}: {message}"
            ),
            Self::InvalidObjectiveEffect {
                scene,
                objective,
                message,
            } => write!(
                f,
                "недопустимый эффект цели {objective:?} в сцене сценария {scene:?}: {message}"
            ),
            Self::VariableKindMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "несоответствие типа переменной сценария {name:?}: ожидается {expected}, получено {actual}"
            ),
            Self::IntegerOutOfSafeRange { context, value } => write!(
                f,
                "целое значение вне точного безопасного диапазона JSON для {context}: {value}"
            ),
            Self::Ogon(error) => write!(f, "ошибка OGON сценария: {error}"),
            Self::InvalidOgonMetadata(message) => write!(f, "недопустимые метаданные OGON сценария: {message}"),
            Self::InvalidOgonStructure(message) => write!(f, "недопустимая структура OGON сценария: {message}"),
        }
    }
}

impl std::error::Error for ScenarioError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidDialogue { source, .. } => Some(source),
            Self::Ogon(source) => Some(source),
            _ => None,
        }
    }
}

impl ScenarioDocument {
    /// Validate the whole document.
    ///
    /// This is a read-only check: the document is not mutated. Errors are deterministic and
    /// reported in document order where applicable.
    pub fn validate(&self) -> Result<(), ScenarioError> {
        self.validate_meta_and_limits()?;
        self.validate_chapters()?;
        self.validate_scene_records()?;
        self.validate_scene_coverage()?;
        self.validate_start_scene()?;
        self.validate_next_scene_refs()?;
        self.validate_variables()
    }

    fn validate_meta_and_limits(&self) -> Result<(), ScenarioError> {
        if self.version != SCENARIO_SCHEMA_VERSION {
            return Err(ScenarioError::UnsupportedVersion(self.version));
        }
        self.title.validate("заголовок сценария")?;
        if let Some(author) = &self.author {
            validate_name_text(author, "автор сценария")?;
        }
        if let Some(description) = &self.description {
            validate_non_empty_text(description, "описание сценария")?;
        }
        if self.chapters.is_empty() {
            return Err(ScenarioError::EmptyChapters);
        }
        if self.chapters.len() > MAX_CHAPTERS {
            return Err(ScenarioError::LimitExceeded {
                context: "количество глав сценария".to_owned(),
                count: self.chapters.len(),
                limit: MAX_CHAPTERS,
            });
        }
        if self.scenes.is_empty() {
            return Err(ScenarioError::EmptyScenes);
        }
        if self.scenes.len() > MAX_SCENES {
            return Err(ScenarioError::LimitExceeded {
                context: "количество сцен сценария".to_owned(),
                count: self.scenes.len(),
                limit: MAX_SCENES,
            });
        }
        if self.variables.len() > MAX_VARIABLES {
            return Err(ScenarioError::LimitExceeded {
                context: "количество переменных сценария".to_owned(),
                count: self.variables.len(),
                limit: MAX_VARIABLES,
            });
        }
        Ok(())
    }

    fn validate_chapters(&self) -> Result<(), ScenarioError> {
        let mut chapter_ids: BTreeSet<String> = BTreeSet::new();
        for chapter in &self.chapters {
            validate_name(&chapter.id, "ID главы сценария")?;
            if !chapter_ids.insert(chapter.id.clone()) {
                return Err(ScenarioError::DuplicateChapter(chapter.id.clone()));
            }
            chapter
                .title
                .validate(&format!("заголовок главы '{}'", chapter.id))?;
            if let Some(summary) = &chapter.summary {
                validate_non_empty_text(summary, &format!("описание главы '{}'", chapter.id))?;
            }
            if chapter.scenes.is_empty() {
                return Err(ScenarioError::EmptyChapter(chapter.id.clone()));
            }
        }
        Ok(())
    }

    fn validate_scene_records(&self) -> Result<(), ScenarioError> {
        for (key, scene) in &self.scenes {
            validate_name(key, "ключ сцены сценария")?;
            validate_name(&scene.id, "ID сцены сценария")?;
            if key != &scene.id {
                return Err(ScenarioError::InvalidId(format!(
                    "ключ карты сцен {key:?} не совпадает с ID сцены {:?}",
                    scene.id
                )));
            }
            validate_scene(scene)?;
        }
        Ok(())
    }

    fn validate_scene_coverage(&self) -> Result<(), ScenarioError> {
        let mut scene_owner: BTreeMap<String, String> = BTreeMap::new();
        for chapter in &self.chapters {
            let mut seen_in_chapter: BTreeSet<String> = BTreeSet::new();
            for scene_id in &chapter.scenes {
                validate_name(scene_id, "ссылка на сцену в главе")?;
                if !self.scenes.contains_key(scene_id) {
                    return Err(ScenarioError::UnknownSceneReference {
                        chapter: chapter.id.clone(),
                        scene: scene_id.clone(),
                    });
                }
                if !seen_in_chapter.insert(scene_id.clone()) {
                    return Err(ScenarioError::DuplicateSceneReference {
                        chapter: chapter.id.clone(),
                        scene: scene_id.clone(),
                    });
                }
                if let Some(first) = scene_owner.get(scene_id) {
                    return Err(ScenarioError::SceneAssignedMultipleTimes {
                        scene: scene_id.clone(),
                        first_chapter: first.clone(),
                        second_chapter: chapter.id.clone(),
                    });
                }
                scene_owner.insert(scene_id.clone(), chapter.id.clone());
            }
        }
        for scene_id in self.scenes.keys() {
            if !scene_owner.contains_key(scene_id) {
                return Err(ScenarioError::OrphanScene(scene_id.clone()));
            }
        }
        Ok(())
    }

    fn validate_start_scene(&self) -> Result<(), ScenarioError> {
        let start = match &self.start_scene {
            Some(start) if !start.is_empty() => start,
            _ => return Err(ScenarioError::MissingStartScene),
        };
        validate_name(start, "стартовая сцена сценария")?;
        if !self.scenes.contains_key(start) {
            return Err(ScenarioError::UnknownStartScene(start.clone()));
        }
        Ok(())
    }

    fn validate_next_scene_refs(&self) -> Result<(), ScenarioError> {
        for scene in self.scenes.values() {
            let mut seen_next: BTreeSet<String> = BTreeSet::new();
            for next in &scene.next_scenes {
                validate_name(next, "ссылка next_scenes")?;
                if !self.scenes.contains_key(next) {
                    return Err(ScenarioError::UnknownNextSceneReference {
                        scene: scene.id.clone(),
                        next: next.clone(),
                    });
                }
                if !seen_next.insert(next.clone()) {
                    return Err(ScenarioError::InvalidId(format!(
                        "сцена {:?} содержит дублирующуюся ссылку next_scenes {next:?}",
                        scene.id
                    )));
                }
            }
        }
        Ok(())
    }

    fn validate_variables(&self) -> Result<(), ScenarioError> {
        let mut variable_names: BTreeSet<String> = BTreeSet::new();
        for (name, variable) in &self.variables {
            if !variable_names.insert(name.clone()) {
                return Err(ScenarioError::DuplicateVariable(name.clone()));
            }
            variable.validate(name)?;
        }
        Ok(())
    }

    /// Returns a scene by id.
    #[must_use]
    pub fn scene(&self, id: &str) -> Option<&ScenarioScene> {
        self.scenes.get(id)
    }

    /// Returns scene ids in chapter/document order.
    #[must_use]
    pub fn scene_ids_in_order(&self) -> Vec<&str> {
        let mut out = Vec::new();
        for chapter in &self.chapters {
            for scene_id in &chapter.scenes {
                out.push(scene_id.as_str());
            }
        }
        out
    }

    /// Returns a dialogue graph by scene id and dialogue id.
    #[must_use]
    pub fn dialogue(&self, scene_id: &str, dialogue_id: &str) -> Option<&DialogueGraph> {
        let scene = self.scenes.get(scene_id)?;
        scene
            .dialogues
            .iter()
            .find(|dialogue| dialogue.id == dialogue_id)
            .map(|dialogue| &dialogue.graph)
    }

    /// Returns a variable declaration by name.
    #[must_use]
    pub fn variable(&self, name: &str) -> Option<&ScenarioVariable> {
        self.variables.get(name)
    }

    /// Returns scene ids that are not reachable from `start_scene` by `next_scenes` edges.
    ///
    /// Reachability is a graph query over explicit scene transitions. It does not consider chapter
    /// order. If `start_scene` is missing or unknown, all scene ids are returned in deterministic
    /// `BTreeMap` order.
    #[must_use]
    pub fn unreachable_scenes(&self) -> Vec<String> {
        let mut reachable: BTreeSet<String> = BTreeSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        if let Some(start) = &self.start_scene {
            if self.scenes.contains_key(start) {
                reachable.insert(start.clone());
                queue.push_back(start.clone());
            }
        }
        while let Some(id) = queue.pop_front() {
            let Some(scene) = self.scenes.get(&id) else {
                continue;
            };
            for next in &scene.next_scenes {
                if self.scenes.contains_key(next) && reachable.insert(next.clone()) {
                    queue.push_back(next.clone());
                }
            }
        }
        self.scenes
            .keys()
            .filter(|id| !reachable.contains(*id))
            .cloned()
            .collect()
    }
}

fn validate_scene(scene: &ScenarioScene) -> Result<(), ScenarioError> {
    scene
        .title
        .validate(&format!("заголовок сцены '{}'", scene.id))?;
    if let Some(summary) = &scene.summary {
        validate_non_empty_text(summary, &format!("описание сцены '{}'", scene.id))?;
    }
    if let Some(location) = &scene.location {
        validate_name(location, "location сцены")?;
    }
    if let Some(notes) = &scene.notes {
        validate_non_empty_text(notes, &format!("заметки сцены '{}'", scene.id))?;
    }
    if scene.objectives.len() > MAX_OBJECTIVES_PER_SCENE {
        return Err(ScenarioError::LimitExceeded {
            context: format!("количество целей в сцене '{}'", scene.id),
            count: scene.objectives.len(),
            limit: MAX_OBJECTIVES_PER_SCENE,
        });
    }
    if scene.dialogues.len() > MAX_DIALOGUES_PER_SCENE {
        return Err(ScenarioError::LimitExceeded {
            context: format!("количество диалогов в сцене '{}'", scene.id),
            count: scene.dialogues.len(),
            limit: MAX_DIALOGUES_PER_SCENE,
        });
    }

    let mut objective_ids: BTreeSet<String> = BTreeSet::new();
    for objective in &scene.objectives {
        validate_name(&objective.id, "ID цели сценария")?;
        if !objective_ids.insert(objective.id.clone()) {
            return Err(ScenarioError::DuplicateObjective {
                scene: scene.id.clone(),
                objective: objective.id.clone(),
            });
        }
        objective.text.validate(&format!(
            "текст цели '{}' сцены '{}'",
            objective.id, scene.id
        ))?;
        if let Some(condition) = &objective.condition {
            validate_objective_condition(&scene.id, &objective.id, condition)?;
        }
        if objective.effects.len() > crate::dialogue::MAX_DIALOGUE_EFFECTS {
            return Err(ScenarioError::LimitExceeded {
                context: format!(
                    "количество эффектов цели '{}' сцены '{}'",
                    objective.id, scene.id
                ),
                count: objective.effects.len(),
                limit: crate::dialogue::MAX_DIALOGUE_EFFECTS,
            });
        }
        for (index, effect) in objective.effects.iter().enumerate() {
            validate_objective_effect(&scene.id, &objective.id, index, effect)?;
        }
    }

    let mut dialogue_ids: BTreeSet<String> = BTreeSet::new();
    for dialogue in &scene.dialogues {
        validate_name(&dialogue.id, "ID диалога сценария")?;
        if !dialogue_ids.insert(dialogue.id.clone()) {
            return Err(ScenarioError::DuplicateDialogue {
                scene: scene.id.clone(),
                dialogue: dialogue.id.clone(),
            });
        }
        if let Some(title) = &dialogue.title {
            title.validate(&format!(
                "заголовок диалога '{}' сцены '{}'",
                dialogue.id, scene.id
            ))?;
        }
        dialogue
            .graph
            .validate()
            .map_err(|source| ScenarioError::InvalidDialogue {
                scene: scene.id.clone(),
                dialogue: dialogue.id.clone(),
                source,
            })?;
    }

    Ok(())
}

fn validate_objective_condition(
    scene_id: &str,
    objective_id: &str,
    condition: &DialogueCondition,
) -> Result<(), ScenarioError> {
    // DialogueCondition::evaluate validates names/ranges/depth and then evaluates.
    // Evaluation against an empty state is deterministic and side-effect free.
    condition
        .evaluate(&DialogueState::new())
        .map(|_| ())
        .map_err(|error| ScenarioError::InvalidObjectiveCondition {
            scene: scene_id.to_owned(),
            objective: objective_id.to_owned(),
            message: error.to_string(),
        })
}

fn validate_objective_effect(
    scene_id: &str,
    objective_id: &str,
    index: usize,
    effect: &DialogueEffect,
) -> Result<(), ScenarioError> {
    let make_err = |message: String| ScenarioError::InvalidObjectiveEffect {
        scene: scene_id.to_owned(),
        objective: objective_id.to_owned(),
        message: format!("эффект {index}: {message}"),
    };

    match effect {
        DialogueEffect::SetFlag { name, .. } | DialogueEffect::EmitEvent { name } => {
            validate_dialogue_name_like(name).map_err(make_err)?;
        }
        DialogueEffect::SetVar { name, value } => {
            validate_dialogue_name_like(name).map_err(make_err)?;
            validate_safe_integer(*value, &format!("эффект {index} set_var '{name}'"))
                .map_err(|e| make_err(e.to_string()))?;
        }
        DialogueEffect::AddVar { name, delta } => {
            validate_dialogue_name_like(name).map_err(make_err)?;
            validate_safe_integer(*delta, &format!("эффект {index} add_var '{name}'"))
                .map_err(|e| make_err(e.to_string()))?;
        }
        DialogueEffect::GiveItem { name, count } | DialogueEffect::TakeItem { name, count } => {
            validate_dialogue_name_like(name).map_err(make_err)?;
            if *count == 0 {
                return Err(make_err(format!(
                    "item-эффект '{name}' должен иметь count >= 1"
                )));
            }
        }
    }
    Ok(())
}

fn validate_dialogue_name_like(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("пустое имя".to_owned());
    }
    let count = name.chars().count();
    if count > MAX_NAME_CHARS {
        return Err(format!(
            "имя содержит {count} символов, максимум {MAX_NAME_CHARS}"
        ));
    }
    if name.chars().any(char::is_control) {
        return Err("имя содержит управляющие символы".to_owned());
    }
    Ok(())
}

fn validate_name(value: &str, context: &str) -> Result<(), ScenarioError> {
    if value.is_empty() {
        return Err(ScenarioError::InvalidId(format!(
            "{context}: пустое значение"
        )));
    }
    let count = value.chars().count();
    if count > MAX_NAME_CHARS {
        return Err(ScenarioError::InvalidId(format!(
            "{context}: длина {count} превышает максимум {MAX_NAME_CHARS}"
        )));
    }
    if value.contains('\0') {
        return Err(ScenarioError::InvalidId(format!("{context}: содержит NUL")));
    }
    let ok = value
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' || ch == '-');
    if !ok {
        return Err(ScenarioError::InvalidId(format!(
            "{context}: разрешены только [A-Za-z0-9_.-], получено {value:?}"
        )));
    }
    Ok(())
}

fn validate_text_field(value: &str, context: &str) -> Result<(), ScenarioError> {
    if value.contains('\0') {
        return Err(ScenarioError::InvalidText(format!(
            "{context}: содержит NUL"
        )));
    }
    let count = value.chars().count();
    if count > MAX_SCENARIO_TEXT_CHARS {
        return Err(ScenarioError::InvalidText(format!(
            "{context}: длина {count} превышает максимум {MAX_SCENARIO_TEXT_CHARS}"
        )));
    }
    Ok(())
}

fn validate_non_empty_text(value: &str, context: &str) -> Result<(), ScenarioError> {
    validate_text_field(value, context)?;
    if value.is_empty() {
        return Err(ScenarioError::InvalidText(format!(
            "{context}: пустое значение"
        )));
    }
    Ok(())
}

fn validate_name_text(value: &str, context: &str) -> Result<(), ScenarioError> {
    if value.contains('\0') {
        return Err(ScenarioError::InvalidText(format!(
            "{context}: содержит NUL"
        )));
    }
    let count = value.chars().count();
    if count == 0 {
        return Err(ScenarioError::InvalidText(format!(
            "{context}: пустое значение"
        )));
    }
    if count > MAX_NAME_CHARS {
        return Err(ScenarioError::InvalidText(format!(
            "{context}: длина {count} превышает максимум {MAX_NAME_CHARS}"
        )));
    }
    Ok(())
}

fn validate_safe_integer(value: i64, context: &str) -> Result<(), ScenarioError> {
    if (-MAX_SAFE_JSON_INTEGER..=MAX_SAFE_JSON_INTEGER).contains(&value) {
        Ok(())
    } else {
        Err(ScenarioError::IntegerOutOfSafeRange {
            context: context.to_owned(),
            value,
        })
    }
}

impl ScenarioDocument {
    /// Serialize the scenario document into an OGON document.
    ///
    /// The document is validated before export. The resulting OGON uses metadata
    /// `#!ogon version 1.0`, `#!format "3tone.scenario"`, and `#!schema "<version>"`.
    /// The full scenario is represented as structured OGON nodes and nested OGON values
    /// (objects/arrays/primitives) without JSON string blobs.
    pub fn to_ogon(&self) -> Result<OgonDocument, ScenarioError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert(
            SCENARIO_OGON_FORMAT_META_KEY.to_owned(),
            SCENARIO_OGON_FORMAT.to_owned(),
        );
        custom.insert(
            SCENARIO_OGON_SCHEMA_META_KEY.to_owned(),
            self.version.to_string(),
        );
        let metadata = OgonMetadata {
            version: Some(crate::ogon::OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        let mut graph = OgonGraph::new();
        graph
            .add_node(scenario_root_node(self))
            .map_err(ogon_graph_error)?;
        for (name, variable) in &self.variables {
            graph
                .add_node(variable_to_ogon_node(name, variable))
                .map_err(ogon_graph_error)?;
        }
        for chapter in &self.chapters {
            graph
                .add_node(chapter_to_ogon_node(chapter))
                .map_err(ogon_graph_error)?;
        }
        for (scene_id, scene) in &self.scenes {
            graph
                .add_node(scene_to_ogon_node(scene_id, scene)?)
                .map_err(ogon_graph_error)?;
        }
        Ok(OgonDocument::from_graph(graph, metadata))
    }

    /// Serialize the scenario document into a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ScenarioError> {
        let doc = self.to_ogon()?;
        doc.to_ogon().map_err(ScenarioError::Ogon)
    }

    /// Parse a scenario document from an OGON document.
    ///
    /// This performs strict structural validation and then calls [`ScenarioDocument::validate`].
    /// The operation is transactional: on error no partial document is returned.
    pub fn from_ogon(document: &OgonDocument) -> Result<Self, ScenarioError> {
        validate_ogon_metadata(&document.metadata)?;

        if !document.schemas.is_empty() {
            return Err(ScenarioError::InvalidOgonStructure(
                "документ OGON сценария не должен содержать схемы".to_owned(),
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(ScenarioError::InvalidOgonStructure(
                "документ OGON сценария не должен содержать рёбра".to_owned(),
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(ScenarioError::InvalidOgonStructure(
                "документ OGON сценария не должен содержать data/table/template блоки".to_owned(),
            ));
        }

        let mut root: Option<&OgonNode> = None;
        let mut variables: BTreeMap<String, ScenarioVariable> = BTreeMap::new();
        let mut chapters: Vec<ScenarioChapter> = Vec::new();
        let mut scenes: BTreeMap<String, ScenarioScene> = BTreeMap::new();

        for node in &document.graph.nodes {
            match node.type_name.as_str() {
                "Scenario" => {
                    if root.is_some() {
                        return Err(ScenarioError::InvalidOgonStructure(
                            "документ OGON сценария содержит более одного узла Scenario".to_owned(),
                        ));
                    }
                    root = Some(node);
                }
                "Variable" => {
                    let variable = variable_from_ogon_node(node)?;
                    if variables.contains_key(&node.id) {
                        return Err(ScenarioError::DuplicateVariable(node.id.clone()));
                    }
                    variables.insert(node.id.clone(), variable);
                }
                "Chapter" => {
                    let chapter = chapter_from_ogon_node(node)?;
                    if chapters.iter().any(|c| c.id == chapter.id) {
                        return Err(ScenarioError::DuplicateChapter(chapter.id.clone()));
                    }
                    chapters.push(chapter);
                }
                "Scene" => {
                    let scene = scene_from_ogon_node(node)?;
                    if scenes.contains_key(&scene.id) {
                        return Err(ScenarioError::DuplicateScene(scene.id.clone()));
                    }
                    scenes.insert(scene.id.clone(), scene);
                }
                other => {
                    return Err(ScenarioError::InvalidOgonStructure(format!(
                        "неизвестный тип узла OGON сценария: {other:?}"
                    )));
                }
            }
        }

        let root = root.ok_or_else(|| {
            ScenarioError::InvalidOgonStructure(
                "документ OGON сценария не содержит корневой узел Scenario".to_owned(),
            )
        })?;
        if root.id != SCENARIO_OGON_ROOT_ID {
            return Err(ScenarioError::InvalidOgonStructure(format!(
                "корневой узел Scenario должен иметь id {SCENARIO_OGON_ROOT_ID:?}, получено {:?}",
                root.id
            )));
        }

        let allowed_root: BTreeSet<&str> =
            ["version", "title", "author", "description", "start_scene"]
                .into_iter()
                .collect();
        reject_unknown_attributes(&root.attributes, &allowed_root, "Scenario")?;

        let version = required_u32_attr(&root.attributes, "version", "Scenario.version")?;
        let title = required_localized_attr(&root.attributes, "title", "Scenario.title")?;
        let author = optional_string_attr(&root.attributes, "author", "Scenario.author")?;
        let description =
            optional_string_attr(&root.attributes, "description", "Scenario.description")?;
        let start_scene =
            optional_string_attr(&root.attributes, "start_scene", "Scenario.start_scene")?;

        let doc = Self {
            version,
            title,
            author,
            description,
            chapters,
            scenes,
            variables,
            start_scene,
        };
        doc.validate()?;
        Ok(doc)
    }

    /// Parse a scenario document from an OGON string.
    ///
    /// Uses only the OGON parser (`crate::ogon`), performs strict metadata/structure checks,
    /// and validates the resulting [`ScenarioDocument`].
    pub fn from_ogon_str(text: &str) -> Result<Self, ScenarioError> {
        if text.trim_start().starts_with('{') {
            return Err(ScenarioError::InvalidOgonStructure(
                "ожидался OGON-документ сценария, получен JSON-подобный заголовок".to_owned(),
            ));
        }
        let document = OgonDocument::parse(text).map_err(ScenarioError::Ogon)?;
        Self::from_ogon(&document)
    }
}

fn scenario_root_node(doc: &ScenarioDocument) -> OgonNode {
    let mut root = OgonNode::new("Scenario", SCENARIO_OGON_ROOT_ID);
    root.attributes
        .insert("version".to_owned(), OgonValue::Int(i64::from(doc.version)));
    root.attributes
        .insert("title".to_owned(), localized_text_to_ogon(&doc.title));
    if let Some(author) = &doc.author {
        root.attributes
            .insert("author".to_owned(), OgonValue::String(author.clone()));
    }
    if let Some(description) = &doc.description {
        root.attributes.insert(
            "description".to_owned(),
            OgonValue::String(description.clone()),
        );
    }
    if let Some(start_scene) = &doc.start_scene {
        root.attributes.insert(
            "start_scene".to_owned(),
            OgonValue::String(start_scene.clone()),
        );
    }
    root
}

fn variable_to_ogon_node(name: &str, variable: &ScenarioVariable) -> OgonNode {
    let mut node = OgonNode::new("Variable", name.to_owned());
    node.attributes.insert(
        "kind".to_owned(),
        OgonValue::String(variable.kind.as_str().to_owned()),
    );
    node.attributes.insert(
        "initial".to_owned(),
        scenario_value_to_ogon(&variable.initial),
    );
    if let Some(description) = &variable.description {
        node.attributes.insert(
            "description".to_owned(),
            OgonValue::String(description.clone()),
        );
    }
    node
}

fn chapter_to_ogon_node(chapter: &ScenarioChapter) -> OgonNode {
    let mut node = OgonNode::new("Chapter", chapter.id.clone());
    node.attributes
        .insert("title".to_owned(), localized_text_to_ogon(&chapter.title));
    if let Some(summary) = &chapter.summary {
        node.attributes
            .insert("summary".to_owned(), OgonValue::String(summary.clone()));
    }
    let scenes = chapter
        .scenes
        .iter()
        .map(|s| OgonValue::String(s.clone()))
        .collect();
    node.attributes
        .insert("scenes".to_owned(), OgonValue::Array(scenes));
    node
}

fn scene_to_ogon_node(scene_id: &str, scene: &ScenarioScene) -> Result<OgonNode, ScenarioError> {
    let mut node = OgonNode::new("Scene", scene_id.to_owned());
    node.attributes
        .insert("title".to_owned(), localized_text_to_ogon(&scene.title));
    if let Some(summary) = &scene.summary {
        node.attributes
            .insert("summary".to_owned(), OgonValue::String(summary.clone()));
    }
    if let Some(location) = &scene.location {
        node.attributes
            .insert("location".to_owned(), OgonValue::String(location.clone()));
    }
    if let Some(notes) = &scene.notes {
        node.attributes
            .insert("notes".to_owned(), OgonValue::String(notes.clone()));
    }
    let next_scenes = scene
        .next_scenes
        .iter()
        .map(|s| OgonValue::String(s.clone()))
        .collect();
    node.attributes
        .insert("next_scenes".to_owned(), OgonValue::Array(next_scenes));
    let objectives = scene
        .objectives
        .iter()
        .map(objective_to_ogon)
        .collect::<Result<Vec<_>, _>>()?;
    node.attributes
        .insert("objectives".to_owned(), OgonValue::Array(objectives));
    let dialogues = scene
        .dialogues
        .iter()
        .map(dialogue_to_ogon)
        .collect::<Result<Vec<_>, _>>()?;
    node.attributes
        .insert("dialogues".to_owned(), OgonValue::Array(dialogues));
    Ok(node)
}
fn ogon_graph_error(error: OgonError) -> ScenarioError {
    ScenarioError::InvalidOgonStructure(format!("ошибка построения OGON-графа: {error}"))
}

fn validate_ogon_metadata(metadata: &OgonMetadata) -> Result<(), ScenarioError> {
    let version = metadata
        .version
        .as_deref()
        .ok_or_else(|| ScenarioError::InvalidOgonMetadata("отсутствует версия OGON".to_owned()))?;
    if version != crate::ogon::OGON_VERSION {
        return Err(ScenarioError::InvalidOgonMetadata(format!(
            "неподдерживаемая версия OGON {version:?}, ожидается {:?}",
            crate::ogon::OGON_VERSION
        )));
    }
    let format = metadata
        .custom
        .get(SCENARIO_OGON_FORMAT_META_KEY)
        .ok_or_else(|| {
            ScenarioError::InvalidOgonMetadata("отсутствует метаданные format".to_owned())
        })?;
    if format != SCENARIO_OGON_FORMAT {
        return Err(ScenarioError::InvalidOgonMetadata(format!(
            "неподдерживаемый формат OGON {format:?}, ожидается {SCENARIO_OGON_FORMAT:?}"
        )));
    }
    let schema = metadata
        .custom
        .get(SCENARIO_OGON_SCHEMA_META_KEY)
        .ok_or_else(|| {
            ScenarioError::InvalidOgonMetadata("отсутствует метаданные schema".to_owned())
        })?;
    let schema_version = schema.parse::<u32>().map_err(|_| {
        ScenarioError::InvalidOgonMetadata(format!(
            "некорректная версия schema в метаданных OGON: {schema:?}"
        ))
    })?;
    if schema_version != SCENARIO_SCHEMA_VERSION {
        return Err(ScenarioError::UnsupportedVersion(schema_version));
    }
    let allowed: BTreeSet<&str> = [SCENARIO_OGON_FORMAT_META_KEY, SCENARIO_OGON_SCHEMA_META_KEY]
        .into_iter()
        .collect();
    for key in metadata.custom.keys() {
        if !allowed.contains(key.as_str()) {
            return Err(ScenarioError::InvalidOgonMetadata(format!(
                "неизвестный ключ метаданных OGON: {key:?}"
            )));
        }
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(ScenarioError::InvalidOgonMetadata(
            "метаданные author/description OGON не используются для сценария; используйте атрибуты Scenario".to_owned(),
        ));
    }
    Ok(())
}

fn reject_unknown_attributes(
    attrs: &BTreeMap<String, OgonValue>,
    allowed: &BTreeSet<&str>,
    context: &str,
) -> Result<(), ScenarioError> {
    for key in attrs.keys() {
        if !allowed.contains(key.as_str()) {
            return Err(ScenarioError::InvalidOgonStructure(format!(
                "неизвестный атрибут {key:?} в узле {context}"
            )));
        }
    }
    Ok(())
}

fn required_attr<'a>(
    attrs: &'a BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<&'a OgonValue, ScenarioError> {
    attrs.get(key).ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("отсутствует атрибут {context}"))
    })
}

fn required_u32_attr(
    attrs: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<u32, ScenarioError> {
    let value = required_attr(attrs, key, context)?;
    let int = value.as_int().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("атрибут {context} должен быть целым числом"))
    })?;
    u32::try_from(int).map_err(|_| {
        ScenarioError::InvalidOgonStructure(format!("атрибут {context} вне диапазона u32: {int}"))
    })
}

fn required_string_attr(
    attrs: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<String, ScenarioError> {
    let value = required_attr(attrs, key, context)?;
    value.as_str().map(str::to_owned).ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("атрибут {context} должен быть строкой"))
    })
}

fn optional_string_attr(
    attrs: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<Option<String>, ScenarioError> {
    match attrs.get(key) {
        None | Some(OgonValue::Null) => Ok(None),
        Some(OgonValue::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(ScenarioError::InvalidOgonStructure(format!(
            "атрибут {context} должен быть строкой или null"
        ))),
    }
}

fn required_array_attr<'a>(
    attrs: &'a BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<&'a [OgonValue], ScenarioError> {
    let value = required_attr(attrs, key, context)?;
    value.as_array().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("атрибут {context} должен быть массивом"))
    })
}

fn localized_text_to_ogon(value: &LocalizedText) -> OgonValue {
    let mut obj = BTreeMap::new();
    obj.insert("en".to_owned(), OgonValue::String(value.en.clone()));
    obj.insert("ru".to_owned(), OgonValue::String(value.ru.clone()));
    OgonValue::Object(obj)
}

fn localized_text_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<LocalizedText, ScenarioError> {
    let obj = value.as_object().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })?;
    let allowed: BTreeSet<&str> = ["en", "ru"].into_iter().collect();
    reject_unknown_attributes(obj, &allowed, context)?;
    let ru = required_string_attr(obj, "ru", &format!("{context}.ru"))?;
    let en = required_string_attr(obj, "en", &format!("{context}.en"))?;
    Ok(LocalizedText { ru, en })
}

fn required_localized_attr(
    attrs: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<LocalizedText, ScenarioError> {
    let value = required_attr(attrs, key, context)?;
    localized_text_from_ogon(value, context)
}

fn optional_localized_attr(
    attrs: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<Option<LocalizedText>, ScenarioError> {
    match attrs.get(key) {
        None | Some(OgonValue::Null) => Ok(None),
        Some(value) => Ok(Some(localized_text_from_ogon(value, context)?)),
    }
}

fn scenario_value_to_ogon(value: &ScenarioValue) -> OgonValue {
    match value {
        ScenarioValue::Bool(v) => OgonValue::Bool(*v),
        ScenarioValue::Int(v) => OgonValue::Int(*v),
        ScenarioValue::Text(v) => OgonValue::String(v.clone()),
    }
}

fn scenario_value_from_ogon(
    kind: ScenarioVariableKind,
    value: &OgonValue,
    context: &str,
) -> Result<ScenarioValue, ScenarioError> {
    match kind {
        ScenarioVariableKind::Bool => match value {
            OgonValue::Bool(v) => Ok(ScenarioValue::Bool(*v)),
            _ => Err(ScenarioError::InvalidOgonStructure(format!(
                "{context} должен быть bool"
            ))),
        },
        ScenarioVariableKind::Int => match value {
            OgonValue::Int(v) => Ok(ScenarioValue::Int(*v)),
            _ => Err(ScenarioError::InvalidOgonStructure(format!(
                "{context} должен быть int"
            ))),
        },
        ScenarioVariableKind::Text => match value {
            OgonValue::String(v) => Ok(ScenarioValue::Text(v.clone())),
            _ => Err(ScenarioError::InvalidOgonStructure(format!(
                "{context} должен быть string"
            ))),
        },
    }
}

fn variable_from_ogon_node(node: &OgonNode) -> Result<ScenarioVariable, ScenarioError> {
    let context = format!("Variable.{id}", id = node.id);
    let allowed: BTreeSet<&str> = ["kind", "initial", "description"].into_iter().collect();
    reject_unknown_attributes(&node.attributes, &allowed, &context)?;
    let kind_str = required_string_attr(&node.attributes, "kind", &format!("{context}.kind"))?;
    let kind = match kind_str.as_str() {
        "bool" => ScenarioVariableKind::Bool,
        "int" => ScenarioVariableKind::Int,
        "text" => ScenarioVariableKind::Text,
        _ => {
            return Err(ScenarioError::InvalidOgonStructure(format!(
                "{context}.kind имеет недопустимое значение {kind_str:?}"
            )))
        }
    };
    let initial_value = required_attr(&node.attributes, "initial", &format!("{context}.initial"))?;
    let initial = scenario_value_from_ogon(kind, initial_value, &format!("{context}.initial"))?;
    let description = optional_string_attr(
        &node.attributes,
        "description",
        &format!("{context}.description"),
    )?;
    Ok(ScenarioVariable {
        kind,
        initial,
        description,
    })
}

fn chapter_from_ogon_node(node: &OgonNode) -> Result<ScenarioChapter, ScenarioError> {
    let context = format!("Chapter.{id}", id = node.id);
    let allowed: BTreeSet<&str> = ["title", "summary", "scenes"].into_iter().collect();
    reject_unknown_attributes(&node.attributes, &allowed, &context)?;
    let title = required_localized_attr(&node.attributes, "title", &format!("{context}.title"))?;
    let summary = optional_string_attr(&node.attributes, "summary", &format!("{context}.summary"))?;
    let scenes_values =
        required_array_attr(&node.attributes, "scenes", &format!("{context}.scenes"))?;
    let mut scenes = Vec::with_capacity(scenes_values.len());
    for (index, value) in scenes_values.iter().enumerate() {
        let scene = value.as_str().ok_or_else(|| {
            ScenarioError::InvalidOgonStructure(format!(
                "{context}.scenes[{index}] должен быть строкой"
            ))
        })?;
        scenes.push(scene.to_owned());
    }
    Ok(ScenarioChapter {
        id: node.id.clone(),
        title,
        summary,
        scenes,
    })
}
fn scene_from_ogon_node(node: &OgonNode) -> Result<ScenarioScene, ScenarioError> {
    let context = format!("Scene.{id}", id = node.id);
    let allowed: BTreeSet<&str> = [
        "title",
        "summary",
        "location",
        "notes",
        "next_scenes",
        "objectives",
        "dialogues",
    ]
    .into_iter()
    .collect();
    reject_unknown_attributes(&node.attributes, &allowed, &context)?;
    let title = required_localized_attr(&node.attributes, "title", &format!("{context}.title"))?;
    let summary = optional_string_attr(&node.attributes, "summary", &format!("{context}.summary"))?;
    let location =
        optional_string_attr(&node.attributes, "location", &format!("{context}.location"))?;
    let notes = optional_string_attr(&node.attributes, "notes", &format!("{context}.notes"))?;
    let next_scenes_values = required_array_attr(
        &node.attributes,
        "next_scenes",
        &format!("{context}.next_scenes"),
    )?;
    let mut next_scenes = Vec::with_capacity(next_scenes_values.len());
    for (index, value) in next_scenes_values.iter().enumerate() {
        let next = value.as_str().ok_or_else(|| {
            ScenarioError::InvalidOgonStructure(format!(
                "{context}.next_scenes[{index}] должен быть строкой"
            ))
        })?;
        next_scenes.push(next.to_owned());
    }
    let objectives_values = required_array_attr(
        &node.attributes,
        "objectives",
        &format!("{context}.objectives"),
    )?;
    let mut objectives = Vec::with_capacity(objectives_values.len());
    for (index, value) in objectives_values.iter().enumerate() {
        objectives.push(objective_from_ogon(
            value,
            &format!("{context}.objectives[{index}]"),
        )?);
    }
    let dialogues_values = required_array_attr(
        &node.attributes,
        "dialogues",
        &format!("{context}.dialogues"),
    )?;
    let mut dialogues = Vec::with_capacity(dialogues_values.len());
    for (index, value) in dialogues_values.iter().enumerate() {
        dialogues.push(dialogue_from_ogon(
            value,
            &format!("{context}.dialogues[{index}]"),
        )?);
    }
    Ok(ScenarioScene {
        id: node.id.clone(),
        title,
        summary,
        location,
        objectives,
        dialogues,
        notes,
        next_scenes,
    })
}

fn objective_to_ogon(objective: &ScenarioObjective) -> Result<OgonValue, ScenarioError> {
    let mut obj = BTreeMap::new();
    if let Some(condition) = &objective.condition {
        obj.insert("condition".to_owned(), condition_to_ogon(condition));
    } else {
        obj.insert("condition".to_owned(), OgonValue::Null);
    }
    let effects = objective
        .effects
        .iter()
        .map(effect_to_ogon)
        .collect::<Vec<_>>();
    obj.insert("effects".to_owned(), OgonValue::Array(effects));
    obj.insert("id".to_owned(), OgonValue::String(objective.id.clone()));
    obj.insert("text".to_owned(), localized_text_to_ogon(&objective.text));
    Ok(OgonValue::Object(obj))
}

fn objective_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<ScenarioObjective, ScenarioError> {
    let obj = value.as_object().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })?;
    let allowed: BTreeSet<&str> = ["id", "text", "condition", "effects"].into_iter().collect();
    reject_unknown_attributes(obj, &allowed, context)?;
    let id = required_string_attr(obj, "id", &format!("{context}.id"))?;
    let text = required_localized_attr(obj, "text", &format!("{context}.text"))?;
    let condition = match obj.get("condition") {
        None | Some(OgonValue::Null) => None,
        Some(value) => Some(condition_from_ogon(value, &format!("{context}.condition"))?),
    };
    let effects_values = required_array_attr(obj, "effects", &format!("{context}.effects"))?;
    let mut effects = Vec::with_capacity(effects_values.len());
    for (index, value) in effects_values.iter().enumerate() {
        effects.push(effect_from_ogon(
            value,
            &format!("{context}.effects[{index}]"),
        )?);
    }
    Ok(ScenarioObjective {
        id,
        text,
        condition,
        effects,
    })
}

fn dialogue_to_ogon(dialogue: &ScenarioDialogue) -> Result<OgonValue, ScenarioError> {
    let mut obj = BTreeMap::new();
    obj.insert("graph".to_owned(), dialogue_graph_to_ogon(&dialogue.graph));
    obj.insert("id".to_owned(), OgonValue::String(dialogue.id.clone()));
    match &dialogue.title {
        Some(title) => {
            obj.insert("title".to_owned(), localized_text_to_ogon(title));
        }
        None => {
            obj.insert("title".to_owned(), OgonValue::Null);
        }
    }
    Ok(OgonValue::Object(obj))
}

fn dialogue_from_ogon(value: &OgonValue, context: &str) -> Result<ScenarioDialogue, ScenarioError> {
    let obj = value.as_object().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })?;
    let allowed: BTreeSet<&str> = ["id", "title", "graph"].into_iter().collect();
    reject_unknown_attributes(obj, &allowed, context)?;
    let id = required_string_attr(obj, "id", &format!("{context}.id"))?;
    let title = optional_localized_attr(obj, "title", &format!("{context}.title"))?;
    let graph_value = required_attr(obj, "graph", &format!("{context}.graph"))?;
    let graph = dialogue_graph_from_ogon(graph_value, &format!("{context}.graph"))?;
    Ok(ScenarioDialogue { id, title, graph })
}

fn dialogue_graph_to_ogon(graph: &DialogueGraph) -> OgonValue {
    let mut obj = BTreeMap::new();
    let nodes = graph.nodes.iter().map(dialogue_node_to_ogon).collect();
    obj.insert("nodes".to_owned(), OgonValue::Array(nodes));
    match &graph.start {
        Some(start) => {
            obj.insert("start".to_owned(), OgonValue::String(start.clone()));
        }
        None => {
            obj.insert("start".to_owned(), OgonValue::Null);
        }
    }
    match &graph.title {
        Some(title) => {
            obj.insert("title".to_owned(), OgonValue::String(title.clone()));
        }
        None => {
            obj.insert("title".to_owned(), OgonValue::Null);
        }
    }
    obj.insert(
        "version".to_owned(),
        OgonValue::Int(i64::from(graph.version)),
    );
    OgonValue::Object(obj)
}

fn dialogue_graph_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<DialogueGraph, ScenarioError> {
    let obj = value.as_object().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })?;
    let allowed: BTreeSet<&str> = ["version", "start", "title", "nodes"].into_iter().collect();
    reject_unknown_attributes(obj, &allowed, context)?;
    let version = required_u32_attr(obj, "version", &format!("{context}.version"))?;
    let start = optional_string_attr(obj, "start", &format!("{context}.start"))?;
    let title = optional_string_attr(obj, "title", &format!("{context}.title"))?;
    let nodes_values = required_array_attr(obj, "nodes", &format!("{context}.nodes"))?;
    let mut nodes = Vec::with_capacity(nodes_values.len());
    for (index, value) in nodes_values.iter().enumerate() {
        nodes.push(dialogue_node_from_ogon(
            value,
            &format!("{context}.nodes[{index}]"),
        )?);
    }
    Ok(DialogueGraph {
        version,
        start,
        title,
        nodes,
    })
}

fn dialogue_node_to_ogon(node: &DialogueNode) -> OgonValue {
    let mut obj = BTreeMap::new();
    let choices = node.choices.iter().map(dialogue_choice_to_ogon).collect();
    obj.insert("choices".to_owned(), OgonValue::Array(choices));
    obj.insert("id".to_owned(), OgonValue::String(node.id.clone()));
    let lines = node
        .lines
        .iter()
        .map(|line| OgonValue::String(line.clone()))
        .collect();
    obj.insert("lines".to_owned(), OgonValue::Array(lines));
    match &node.next {
        Some(next) => {
            obj.insert("next".to_owned(), OgonValue::String(next.clone()));
        }
        None => {
            obj.insert("next".to_owned(), OgonValue::Null);
        }
    }
    let on_enter = node.on_enter.iter().map(effect_to_ogon).collect();
    obj.insert("on_enter".to_owned(), OgonValue::Array(on_enter));
    match &node.portrait {
        Some(portrait) => {
            obj.insert("portrait".to_owned(), OgonValue::String(portrait.clone()));
        }
        None => {
            obj.insert("portrait".to_owned(), OgonValue::Null);
        }
    }
    obj.insert(
        "speaker".to_owned(),
        OgonValue::String(node.speaker.clone()),
    );
    OgonValue::Object(obj)
}

fn dialogue_node_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<DialogueNode, ScenarioError> {
    let obj = value.as_object().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })?;
    let allowed: BTreeSet<&str> = [
        "id", "speaker", "portrait", "lines", "next", "choices", "on_enter",
    ]
    .into_iter()
    .collect();
    reject_unknown_attributes(obj, &allowed, context)?;
    let id = required_string_attr(obj, "id", &format!("{context}.id"))?;
    let speaker = required_string_attr(obj, "speaker", &format!("{context}.speaker"))?;
    let portrait = optional_string_attr(obj, "portrait", &format!("{context}.portrait"))?;
    let lines_values = required_array_attr(obj, "lines", &format!("{context}.lines"))?;
    let mut lines = Vec::with_capacity(lines_values.len());
    for (index, value) in lines_values.iter().enumerate() {
        let line = value.as_str().ok_or_else(|| {
            ScenarioError::InvalidOgonStructure(format!(
                "{context}.lines[{index}] должен быть строкой"
            ))
        })?;
        lines.push(line.to_owned());
    }
    let next = optional_string_attr(obj, "next", &format!("{context}.next"))?;
    let choices_values = required_array_attr(obj, "choices", &format!("{context}.choices"))?;
    let mut choices = Vec::with_capacity(choices_values.len());
    for (index, value) in choices_values.iter().enumerate() {
        choices.push(dialogue_choice_from_ogon(
            value,
            &format!("{context}.choices[{index}]"),
        )?);
    }
    let on_enter_values = required_array_attr(obj, "on_enter", &format!("{context}.on_enter"))?;
    let mut on_enter = Vec::with_capacity(on_enter_values.len());
    for (index, value) in on_enter_values.iter().enumerate() {
        on_enter.push(effect_from_ogon(
            value,
            &format!("{context}.on_enter[{index}]"),
        )?);
    }
    Ok(DialogueNode {
        id,
        speaker,
        portrait,
        lines,
        next,
        choices,
        on_enter,
    })
}

fn dialogue_choice_to_ogon(choice: &DialogueChoice) -> OgonValue {
    let mut obj = BTreeMap::new();
    match &choice.condition {
        Some(condition) => {
            obj.insert("condition".to_owned(), condition_to_ogon(condition));
        }
        None => {
            obj.insert("condition".to_owned(), OgonValue::Null);
        }
    }
    let effects = choice.effects.iter().map(effect_to_ogon).collect();
    obj.insert("effects".to_owned(), OgonValue::Array(effects));
    match &choice.next {
        Some(next) => {
            obj.insert("next".to_owned(), OgonValue::String(next.clone()));
        }
        None => {
            obj.insert("next".to_owned(), OgonValue::Null);
        }
    }
    obj.insert("text".to_owned(), OgonValue::String(choice.text.clone()));
    OgonValue::Object(obj)
}

fn dialogue_choice_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<DialogueChoice, ScenarioError> {
    let obj = value.as_object().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })?;
    let allowed: BTreeSet<&str> = ["text", "next", "condition", "effects"]
        .into_iter()
        .collect();
    reject_unknown_attributes(obj, &allowed, context)?;
    let text = required_string_attr(obj, "text", &format!("{context}.text"))?;
    let next = optional_string_attr(obj, "next", &format!("{context}.next"))?;
    let condition = match obj.get("condition") {
        None | Some(OgonValue::Null) => None,
        Some(value) => Some(condition_from_ogon(value, &format!("{context}.condition"))?),
    };
    let effects_values = required_array_attr(obj, "effects", &format!("{context}.effects"))?;
    let mut effects = Vec::with_capacity(effects_values.len());
    for (index, value) in effects_values.iter().enumerate() {
        effects.push(effect_from_ogon(
            value,
            &format!("{context}.effects[{index}]"),
        )?);
    }
    Ok(DialogueChoice {
        text,
        next,
        condition,
        effects,
    })
}

fn condition_to_ogon(condition: &DialogueCondition) -> OgonValue {
    let mut obj = BTreeMap::new();
    match condition {
        DialogueCondition::Flag { name, value } => {
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert("type".to_owned(), OgonValue::String("flag".to_owned()));
            if let Some(v) = value {
                obj.insert("value".to_owned(), OgonValue::Bool(*v));
            }
        }
        DialogueCondition::Not(inner) => {
            obj.insert("condition".to_owned(), condition_to_ogon(inner));
            obj.insert("type".to_owned(), OgonValue::String("not".to_owned()));
        }
        DialogueCondition::All(conditions) => {
            let items = conditions.iter().map(condition_to_ogon).collect();
            obj.insert("conditions".to_owned(), OgonValue::Array(items));
            obj.insert("type".to_owned(), OgonValue::String("all".to_owned()));
        }
        DialogueCondition::Any(conditions) => {
            let items = conditions.iter().map(condition_to_ogon).collect();
            obj.insert("conditions".to_owned(), OgonValue::Array(items));
            obj.insert("type".to_owned(), OgonValue::String("any".to_owned()));
        }
        DialogueCondition::VarCompare { name, op, value } => {
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert("op".to_owned(), OgonValue::String(op.as_str().to_owned()));
            obj.insert(
                "type".to_owned(),
                OgonValue::String("var_compare".to_owned()),
            );
            obj.insert("value".to_owned(), OgonValue::Int(*value));
        }
        DialogueCondition::HasItem { name, count } => {
            obj.insert("count".to_owned(), OgonValue::Int(i64::from(*count)));
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert("type".to_owned(), OgonValue::String("has_item".to_owned()));
        }
    }
    OgonValue::Object(obj)
}

fn condition_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<DialogueCondition, ScenarioError> {
    let obj = value.as_object().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })?;
    let type_name = required_string_attr(obj, "type", &format!("{context}.type"))?;
    match type_name.as_str() {
        "flag" => {
            let allowed: BTreeSet<&str> = ["type", "name", "value"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            let value = match obj.get("value") {
                None | Some(OgonValue::Null) => None,
                Some(OgonValue::Bool(v)) => Some(*v),
                Some(_) => {
                    return Err(ScenarioError::InvalidOgonStructure(format!(
                        "{context}.value должен быть bool или null"
                    )))
                }
            };
            Ok(DialogueCondition::Flag { name, value })
        }
        "not" => {
            let allowed: BTreeSet<&str> = ["type", "condition"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let inner = required_attr(obj, "condition", &format!("{context}.condition"))?;
            Ok(DialogueCondition::Not(Box::new(condition_from_ogon(
                inner,
                &format!("{context}.condition"),
            )?)))
        }
        "all" | "any" => {
            let allowed: BTreeSet<&str> = ["type", "conditions"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let items = required_array_attr(obj, "conditions", &format!("{context}.conditions"))?;
            let mut conditions = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                conditions.push(condition_from_ogon(
                    item,
                    &format!("{context}.conditions[{index}]"),
                )?);
            }
            if type_name == "all" {
                Ok(DialogueCondition::All(conditions))
            } else {
                Ok(DialogueCondition::Any(conditions))
            }
        }
        "var_compare" => {
            let allowed: BTreeSet<&str> = ["type", "name", "op", "value"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            let op_text = required_string_attr(obj, "op", &format!("{context}.op"))?;
            let op = parse_compare_op(&op_text).ok_or_else(|| {
                ScenarioError::InvalidOgonStructure(format!(
                    "{context}.op имеет недопустимое значение {op_text:?}"
                ))
            })?;
            let value = required_i64_attr(obj, "value", &format!("{context}.value"))?;
            Ok(DialogueCondition::VarCompare { name, op, value })
        }
        "has_item" => {
            let allowed: BTreeSet<&str> = ["type", "name", "count"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            let count = required_u32_attr(obj, "count", &format!("{context}.count"))?;
            Ok(DialogueCondition::HasItem { name, count })
        }
        _ => Err(ScenarioError::InvalidOgonStructure(format!(
            "{context}.type имеет неизвестное значение {type_name:?}"
        ))),
    }
}

fn parse_compare_op(value: &str) -> Option<CompareOp> {
    match value {
        "eq" => Some(CompareOp::Eq),
        "not_eq" => Some(CompareOp::NotEq),
        "lt" => Some(CompareOp::Lt),
        "le" => Some(CompareOp::Le),
        "gt" => Some(CompareOp::Gt),
        "ge" => Some(CompareOp::Ge),
        _ => None,
    }
}

fn required_i64_attr(
    attrs: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<i64, ScenarioError> {
    let value = required_attr(attrs, key, context)?;
    value.as_int().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть целым числом"))
    })
}

fn effect_to_ogon(effect: &DialogueEffect) -> OgonValue {
    let mut obj = BTreeMap::new();
    match effect {
        DialogueEffect::SetFlag { name, value } => {
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert("type".to_owned(), OgonValue::String("set_flag".to_owned()));
            obj.insert("value".to_owned(), OgonValue::Bool(*value));
        }
        DialogueEffect::SetVar { name, value } => {
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert("type".to_owned(), OgonValue::String("set_var".to_owned()));
            obj.insert("value".to_owned(), OgonValue::Int(*value));
        }
        DialogueEffect::AddVar { name, delta } => {
            obj.insert("delta".to_owned(), OgonValue::Int(*delta));
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert("type".to_owned(), OgonValue::String("add_var".to_owned()));
        }
        DialogueEffect::GiveItem { name, count } => {
            obj.insert("count".to_owned(), OgonValue::Int(i64::from(*count)));
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert("type".to_owned(), OgonValue::String("give_item".to_owned()));
        }
        DialogueEffect::TakeItem { name, count } => {
            obj.insert("count".to_owned(), OgonValue::Int(i64::from(*count)));
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert("type".to_owned(), OgonValue::String("take_item".to_owned()));
        }
        DialogueEffect::EmitEvent { name } => {
            obj.insert("name".to_owned(), OgonValue::String(name.clone()));
            obj.insert(
                "type".to_owned(),
                OgonValue::String("emit_event".to_owned()),
            );
        }
    }
    OgonValue::Object(obj)
}

fn effect_from_ogon(value: &OgonValue, context: &str) -> Result<DialogueEffect, ScenarioError> {
    let obj = value.as_object().ok_or_else(|| {
        ScenarioError::InvalidOgonStructure(format!("{context} должен быть объектом"))
    })?;
    let type_name = required_string_attr(obj, "type", &format!("{context}.type"))?;
    match type_name.as_str() {
        "set_flag" => {
            let allowed: BTreeSet<&str> = ["type", "name", "value"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            let value = required_attr(obj, "value", &format!("{context}.value"))?;
            let value = value.as_bool().ok_or_else(|| {
                ScenarioError::InvalidOgonStructure(format!("{context}.value должен быть bool"))
            })?;
            Ok(DialogueEffect::SetFlag { name, value })
        }
        "set_var" => {
            let allowed: BTreeSet<&str> = ["type", "name", "value"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            let value = required_i64_attr(obj, "value", &format!("{context}.value"))?;
            Ok(DialogueEffect::SetVar { name, value })
        }
        "add_var" => {
            let allowed: BTreeSet<&str> = ["type", "name", "delta"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            let delta = required_i64_attr(obj, "delta", &format!("{context}.delta"))?;
            Ok(DialogueEffect::AddVar { name, delta })
        }
        "give_item" => {
            let allowed: BTreeSet<&str> = ["type", "name", "count"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            let count = required_u32_attr(obj, "count", &format!("{context}.count"))?;
            Ok(DialogueEffect::GiveItem { name, count })
        }
        "take_item" => {
            let allowed: BTreeSet<&str> = ["type", "name", "count"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            let count = required_u32_attr(obj, "count", &format!("{context}.count"))?;
            Ok(DialogueEffect::TakeItem { name, count })
        }
        "emit_event" => {
            let allowed: BTreeSet<&str> = ["type", "name"].into_iter().collect();
            reject_unknown_attributes(obj, &allowed, context)?;
            let name = required_string_attr(obj, "name", &format!("{context}.name"))?;
            Ok(DialogueEffect::EmitEvent { name })
        }
        _ => Err(ScenarioError::InvalidOgonStructure(format!(
            "{context}.type имеет неизвестное значение {type_name:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialogue::{
        CompareOp, DialogueChoice, DialogueCondition, DialogueEffect, DialogueGraph, DialogueNode,
    };

    fn loc(ru: &str, en: &str) -> LocalizedText {
        LocalizedText::new(ru, en)
    }

    fn sample_dialogue_graph(id_suffix: &str) -> DialogueGraph {
        DialogueGraph {
            version: 1,
            start: Some(format!("start_{id_suffix}")),
            title: Some("dlg".to_owned()),
            nodes: vec![
                DialogueNode {
                    id: format!("start_{id_suffix}"),
                    speaker: "Elder".to_owned(),
                    portrait: None,
                    lines: vec!["Hello".to_owned()],
                    next: None,
                    choices: vec![DialogueChoice {
                        text: "Go".to_owned(),
                        next: Some(format!("end_{id_suffix}")),
                        condition: Some(DialogueCondition::VarCompare {
                            name: "gold".to_owned(),
                            op: CompareOp::Ge,
                            value: 0,
                        }),
                        effects: vec![DialogueEffect::SetFlag {
                            name: "met".to_owned(),
                            value: true,
                        }],
                    }],
                    on_enter: vec![DialogueEffect::EmitEvent {
                        name: "sfx.hello".to_owned(),
                    }],
                },
                DialogueNode {
                    id: format!("end_{id_suffix}"),
                    speaker: "Elder".to_owned(),
                    portrait: None,
                    lines: vec!["Bye".to_owned()],
                    next: None,
                    choices: Vec::new(),
                    on_enter: Vec::new(),
                },
            ],
        }
    }

    fn sample_scene_village() -> ScenarioScene {
        ScenarioScene {
            id: "village".to_owned(),
            title: loc("Деревня", "Village"),
            summary: Some("Start".to_owned()),
            location: Some("loc.village".to_owned()),
            objectives: vec![ScenarioObjective {
                id: "meet_elder".to_owned(),
                text: loc("Поговорить со старейшиной", "Meet the elder"),
                condition: Some(DialogueCondition::Flag {
                    name: "has_met_elder".to_owned(),
                    value: Some(false),
                }),
                effects: vec![DialogueEffect::SetFlag {
                    name: "quest_started".to_owned(),
                    value: true,
                }],
            }],
            dialogues: vec![ScenarioDialogue {
                id: "elder_talk".to_owned(),
                title: Some(loc("Разговор", "Talk")),
                graph: sample_dialogue_graph("village"),
            }],
            notes: Some("Intro scene".to_owned()),
            next_scenes: vec!["forest".to_owned()],
        }
    }

    fn sample_scene_simple(
        id: &str,
        ru: &str,
        en: &str,
        dialogue_id: Option<&str>,
    ) -> ScenarioScene {
        let dialogues = match dialogue_id {
            Some(dialogue) => vec![ScenarioDialogue {
                id: dialogue.to_owned(),
                title: None,
                graph: sample_dialogue_graph(id),
            }],
            None => Vec::new(),
        };
        ScenarioScene {
            id: id.to_owned(),
            title: loc(ru, en),
            summary: None,
            location: None,
            objectives: Vec::new(),
            dialogues,
            notes: None,
            next_scenes: Vec::new(),
        }
    }

    fn sample_document() -> ScenarioDocument {
        let mut scenes = BTreeMap::new();
        scenes.insert("village".to_owned(), sample_scene_village());
        scenes.insert(
            "forest".to_owned(),
            sample_scene_simple("forest", "Лес", "Forest", Some("ambush")),
        );
        scenes.insert(
            "camp".to_owned(),
            sample_scene_simple("camp", "Лагерь", "Camp", None),
        );

        let mut variables = BTreeMap::new();
        variables.insert(
            "gold".to_owned(),
            ScenarioVariable {
                kind: ScenarioVariableKind::Int,
                initial: ScenarioValue::Int(10),
                description: Some("Player gold".to_owned()),
            },
        );
        variables.insert(
            "has_key".to_owned(),
            ScenarioVariable {
                kind: ScenarioVariableKind::Bool,
                initial: ScenarioValue::Bool(false),
                description: None,
            },
        );
        variables.insert(
            "player_name".to_owned(),
            ScenarioVariable {
                kind: ScenarioVariableKind::Text,
                initial: ScenarioValue::Text("Hero".to_owned()),
                description: None,
            },
        );

        ScenarioDocument {
            version: SCENARIO_SCHEMA_VERSION,
            title: loc("История", "Story"),
            author: Some("Author".to_owned()),
            description: Some("Desc".to_owned()),
            chapters: vec![
                ScenarioChapter {
                    id: "ch1".to_owned(),
                    title: loc("Глава 1", "Chapter 1"),
                    summary: Some("Begin".to_owned()),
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

    #[test]
    fn valid_scenario_validates_and_queries_are_deterministic() {
        let doc = sample_document();
        doc.validate().expect("valid");
        doc.validate().expect("idempotent");

        assert_eq!(doc.scene_ids_in_order(), vec!["village", "forest", "camp"]);
        assert!(doc.scene("village").is_some());
        assert!(doc.scene("missing").is_none());
        assert!(doc.dialogue("village", "elder_talk").is_some());
        assert!(doc.dialogue("village", "nope").is_none());
        assert!(doc.variable("gold").is_some());
        assert_eq!(doc.unreachable_scenes(), vec!["camp".to_owned()]);

        let doc2 = sample_document();
        assert_eq!(doc.scene_ids_in_order(), doc2.scene_ids_in_order());
        assert_eq!(doc.unreachable_scenes(), doc2.unreachable_scenes());
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut doc = sample_document();
        doc.version = 2;
        assert_eq!(doc.validate(), Err(ScenarioError::UnsupportedVersion(2)));
    }

    #[test]
    fn rejects_duplicate_chapter_scene_objective_dialogue_ids() {
        let mut doc = sample_document();
        doc.chapters.push(doc.chapters[0].clone());
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::DuplicateChapter("ch1".to_owned()))
        );

        let mut doc = sample_document();
        let scene = doc.scenes.get("village").expect("scene").clone();
        doc.scenes.insert("village2".to_owned(), {
            let mut s = scene.clone();
            s.id = "village2".to_owned();
            s
        });
        // map key/id mismatch is caught
        let err = doc.validate().unwrap_err();
        assert!(matches!(
            err,
            ScenarioError::InvalidId(_) | ScenarioError::OrphanScene(_)
        ));

        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.objectives.push(scene.objectives[0].clone());
        }
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::DuplicateObjective {
                scene: "village".to_owned(),
                objective: "meet_elder".to_owned(),
            })
        );

        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.dialogues.push(scene.dialogues[0].clone());
        }
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::DuplicateDialogue {
                scene: "village".to_owned(),
                dialogue: "elder_talk".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_unknown_and_duplicate_scene_references_and_orphan_scene() {
        let mut doc = sample_document();
        doc.chapters[0].scenes.push("missing".to_owned());
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::UnknownSceneReference {
                chapter: "ch1".to_owned(),
                scene: "missing".to_owned(),
            })
        );

        let mut doc = sample_document();
        doc.chapters[0].scenes.push("village".to_owned());
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::DuplicateSceneReference {
                chapter: "ch1".to_owned(),
                scene: "village".to_owned(),
            })
        );

        let mut doc = sample_document();
        doc.chapters[1].scenes.push("village".to_owned());
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::SceneAssignedMultipleTimes {
                scene: "village".to_owned(),
                first_chapter: "ch1".to_owned(),
                second_chapter: "ch2".to_owned(),
            })
        );

        let mut doc = sample_document();
        doc.chapters[1].scenes.clear();
        doc.chapters[1].scenes.push("forest".to_owned()); // camp becomes orphan
                                                          // ch2 now has forest which is already in ch1
        let err = doc.validate().unwrap_err();
        assert!(matches!(
            err,
            ScenarioError::SceneAssignedMultipleTimes { .. } | ScenarioError::OrphanScene(_)
        ));
    }

    #[test]
    fn rejects_missing_or_unknown_start_scene() {
        let mut doc = sample_document();
        doc.start_scene = None;
        assert_eq!(doc.validate(), Err(ScenarioError::MissingStartScene));

        let mut doc = sample_document();
        doc.start_scene = Some("missing".to_owned());
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::UnknownStartScene("missing".to_owned()))
        );
    }

    #[test]
    fn rejects_invalid_dialogue_graph() {
        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.dialogues[0].graph.start = Some("nope".to_owned());
        }
        let err = doc.validate().unwrap_err();
        match err {
            ScenarioError::InvalidDialogue {
                scene,
                dialogue,
                source,
            } => {
                assert_eq!(scene, "village");
                assert_eq!(dialogue, "elder_talk");
                assert!(matches!(source, DialogueError::UnknownStart(_)));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn rejects_variable_kind_mismatch_and_duplicate_variable() {
        let mut doc = sample_document();
        doc.variables.insert(
            "gold".to_owned(),
            ScenarioVariable {
                kind: ScenarioVariableKind::Int,
                initial: ScenarioValue::Bool(true),
                description: None,
            },
        );
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::VariableKindMismatch {
                name: "gold".to_owned(),
                expected: "int".to_owned(),
                actual: "bool".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_invalid_ids_nul_and_too_long_text() {
        let mut doc = sample_document();
        doc.chapters[0].id = "bad id".to_owned();
        assert!(matches!(doc.validate(), Err(ScenarioError::InvalidId(_))));

        let mut doc = sample_document();
        doc.title.ru = "a\0b".to_owned();
        assert!(matches!(doc.validate(), Err(ScenarioError::InvalidText(_))));

        let mut doc = sample_document();
        doc.author = Some("x".repeat(MAX_NAME_CHARS + 1));
        assert!(matches!(doc.validate(), Err(ScenarioError::InvalidText(_))));

        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.notes = Some("n".repeat(MAX_SCENARIO_TEXT_CHARS + 1));
        }
        assert!(matches!(doc.validate(), Err(ScenarioError::InvalidText(_))));
    }

    #[test]
    fn rejects_limits() {
        let mut doc = sample_document();
        doc.chapters.clear();
        for i in 0..=MAX_CHAPTERS {
            doc.chapters.push(ScenarioChapter {
                id: format!("ch{i}"),
                title: loc("T", "T"),
                summary: None,
                scenes: vec!["village".to_owned()],
            });
        }
        assert!(matches!(
            doc.validate(),
            Err(ScenarioError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn unreachable_scenes_uses_next_scenes_from_start() {
        let mut doc = sample_document();
        // camp is not reachable from village->forest
        assert_eq!(doc.unreachable_scenes(), vec!["camp".to_owned()]);
        if let Some(scene) = doc.scenes.get_mut("forest") {
            scene.next_scenes.push("camp".to_owned());
        }
        assert!(doc.unreachable_scenes().is_empty());
        doc.start_scene = Some("camp".to_owned());
        let mut unreachable = doc.unreachable_scenes();
        unreachable.sort();
        assert_eq!(unreachable, vec!["forest".to_owned(), "village".to_owned()]);
    }

    #[test]
    fn rejects_unknown_next_scene_ref() {
        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.next_scenes.push("missing".to_owned());
        }
        assert_eq!(
            doc.validate(),
            Err(ScenarioError::UnknownNextSceneReference {
                scene: "village".to_owned(),
                next: "missing".to_owned(),
            })
        );
    }

    #[test]
    fn rejects_invalid_objective_condition_and_effect() {
        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.objectives[0].condition = Some(DialogueCondition::HasItem {
                name: "key".to_owned(),
                count: 0,
            });
        }
        assert!(matches!(
            doc.validate(),
            Err(ScenarioError::InvalidObjectiveCondition { .. })
        ));

        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.objectives[0].effects = vec![DialogueEffect::GiveItem {
                name: "key".to_owned(),
                count: 0,
            }];
        }
        assert!(matches!(
            doc.validate(),
            Err(ScenarioError::InvalidObjectiveEffect { .. })
        ));
    }

    #[test]
    fn localized_text_rules() {
        assert!(LocalizedText::new("", "").validate("t").is_err());
        assert!(LocalizedText::new("ru", "").validate("t").is_ok());
        assert!(LocalizedText::new("", "en").validate("t").is_ok());
        let bad = LocalizedText::new("a\0b", "");
        assert!(matches!(
            bad.validate("t"),
            Err(ScenarioError::InvalidText(_))
        ));
    }

    #[test]
    fn determinism_benchmark_smoke() {
        // No Instant/std::time; just repeated deterministic work.
        let mut checksum: u64 = 0;
        for i in 0..200u64 {
            let mut doc = sample_document();
            if let Some(var) = doc.variables.get_mut("gold") {
                var.initial = ScenarioValue::Int(i as i64);
            }
            doc.validate().expect("valid");
            checksum = checksum.wrapping_add(doc.scene_ids_in_order().len() as u64);
            checksum = checksum.wrapping_add(doc.unreachable_scenes().len() as u64);
            checksum = checksum.wrapping_add(doc.variables.len() as u64);
        }
        assert_eq!(checksum, 200 * (3 + 1 + 3));
    }
    fn enriched_sample_document() -> ScenarioDocument {
        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("forest") {
            scene.next_scenes = vec!["camp".to_owned()];
            scene.notes = Some("Forest note".to_owned());
            scene.location = Some("loc.forest".to_owned());
            scene.objectives.push(ScenarioObjective {
                id: "find_path".to_owned(),
                text: loc("Найти путь", "Find path"),
                condition: Some(DialogueCondition::Any(vec![
                    DialogueCondition::Flag {
                        name: "has_map".to_owned(),
                        value: None,
                    },
                    DialogueCondition::Not(Box::new(DialogueCondition::HasItem {
                        name: "rusty_key".to_owned(),
                        count: 1,
                    })),
                ])),
                effects: vec![
                    DialogueEffect::AddVar {
                        name: "gold".to_owned(),
                        delta: -1,
                    },
                    DialogueEffect::GiveItem {
                        name: "map".to_owned(),
                        count: 1,
                    },
                    DialogueEffect::TakeItem {
                        name: "rusty_key".to_owned(),
                        count: 1,
                    },
                    DialogueEffect::EmitEvent {
                        name: "sfx.path".to_owned(),
                    },
                ],
            });
            scene.dialogues.push(ScenarioDialogue {
                id: "ambush_extra".to_owned(),
                title: Some(loc("Засада", "Ambush")),
                graph: DialogueGraph {
                    version: 1,
                    start: Some("n1".to_owned()),
                    title: Some("Ambush graph".to_owned()),
                    nodes: vec![
                        DialogueNode {
                            id: "n1".to_owned(),
                            speaker: "Bandit".to_owned(),
                            portrait: Some("portraits/bandit".to_owned()),
                            lines: vec!["Stop!".to_owned(), "Give me gold.".to_owned()],
                            next: None,
                            choices: vec![
                                DialogueChoice {
                                    text: "Fight".to_owned(),
                                    next: Some("n2".to_owned()),
                                    condition: Some(DialogueCondition::All(vec![
                                        DialogueCondition::VarCompare {
                                            name: "gold".to_owned(),
                                            op: CompareOp::Ge,
                                            value: 1,
                                        },
                                        DialogueCondition::Flag {
                                            name: "has_key".to_owned(),
                                            value: Some(false),
                                        },
                                    ])),
                                    effects: vec![DialogueEffect::SetVar {
                                        name: "gold".to_owned(),
                                        value: 0,
                                    }],
                                },
                                DialogueChoice {
                                    text: "Run".to_owned(),
                                    next: None,
                                    condition: None,
                                    effects: vec![DialogueEffect::SetFlag {
                                        name: "escaped".to_owned(),
                                        value: true,
                                    }],
                                },
                            ],
                            on_enter: vec![DialogueEffect::EmitEvent {
                                name: "sfx.ambush".to_owned(),
                            }],
                        },
                        DialogueNode {
                            id: "n2".to_owned(),
                            speaker: "Bandit".to_owned(),
                            portrait: None,
                            lines: vec!["Argh".to_owned()],
                            next: None,
                            choices: Vec::new(),
                            on_enter: Vec::new(),
                        },
                    ],
                },
            });
        }
        doc
    }

    #[test]
    fn ogon_round_trip_full_fixture_is_lossless_and_deterministic() {
        let doc = enriched_sample_document();
        let ogon1 = doc.to_ogon_string().expect("export ogon");
        let ogon2 = doc.to_ogon_string().expect("export ogon 2");
        assert_eq!(ogon1, ogon2, "export must be byte-identical");
        assert!(ogon1.contains("#!ogon version 1.0"));
        assert!(ogon1.contains("format \"3tone.scenario\""));
        assert!(ogon1.contains("schema \"1\""));
        assert!(
            !ogon1.contains("\"nodes\":[{"),
            "must not contain JSON graph blob"
        );
        let restored = ScenarioDocument::from_ogon_str(&ogon1).expect("import ogon");
        assert_eq!(restored, doc);
        let parsed = crate::ogon::OgonDocument::parse(&ogon1).expect("parse ogon");
        let restored2 = ScenarioDocument::from_ogon(&parsed).expect("import from ogon doc");
        assert_eq!(restored2, doc);
    }

    #[test]
    fn ogon_rejects_invalid_metadata_version_and_format() {
        let doc = sample_document();
        let mut ogon = doc.to_ogon().expect("ogon");
        ogon.metadata
            .custom
            .insert("schema".to_owned(), "2".to_owned());
        let err = ScenarioDocument::from_ogon(&ogon).unwrap_err();
        assert_eq!(err, ScenarioError::UnsupportedVersion(2));

        let mut ogon = doc.to_ogon().expect("ogon");
        ogon.metadata
            .custom
            .insert("format".to_owned(), "other".to_owned());
        let err = ScenarioDocument::from_ogon(&ogon).unwrap_err();
        assert!(matches!(err, ScenarioError::InvalidOgonMetadata(_)));

        let mut ogon = doc.to_ogon().expect("ogon");
        ogon.metadata.version = Some("2.0".to_owned());
        let err = ScenarioDocument::from_ogon(&ogon).unwrap_err();
        assert!(matches!(err, ScenarioError::InvalidOgonMetadata(_)));
    }

    #[test]
    fn ogon_rejects_unknown_fields_duplicates_and_broken_structure() {
        let doc = sample_document();
        let mut ogon = doc.to_ogon().expect("ogon");
        if let Some(node) = ogon.graph.nodes.iter_mut().find(|n| n.id == "village") {
            node.attributes
                .insert("unknown".to_owned(), OgonValue::Bool(true));
        }
        let err = ScenarioDocument::from_ogon(&ogon).unwrap_err();
        assert!(matches!(err, ScenarioError::InvalidOgonStructure(_)));

        let mut ogon = doc.to_ogon().expect("ogon");
        let extra = ogon
            .graph
            .nodes
            .iter()
            .find(|n| n.id == "village")
            .cloned()
            .expect("scene");
        ogon.graph.nodes.push(extra);
        let err = ScenarioDocument::from_ogon(&ogon).unwrap_err();
        assert!(matches!(err, ScenarioError::DuplicateScene(_)));

        let mut ogon = doc.to_ogon().expect("ogon");
        ogon.graph.nodes.retain(|n| n.type_name != "Scenario");
        let err = ScenarioDocument::from_ogon(&ogon).unwrap_err();
        assert!(matches!(err, ScenarioError::InvalidOgonStructure(_)));
    }

    #[test]
    fn ogon_rejects_json_header_and_malformed_text() {
        let err = ScenarioDocument::from_ogon_str("{\"version\":1}").unwrap_err();
        assert!(matches!(err, ScenarioError::InvalidOgonStructure(_)));

        let err = ScenarioDocument::from_ogon_str("@Scenario bad").unwrap_err();
        assert!(matches!(
            err,
            ScenarioError::Ogon(_)
                | ScenarioError::InvalidOgonStructure(_)
                | ScenarioError::InvalidOgonMetadata(_)
        ));

        let err = ScenarioDocument::from_ogon_str(
            "#!ogon version 1.0\n@Scenario scenario (title={ru=\"R\", en=\"E\"}",
        )
        .unwrap_err();
        assert!(matches!(err, ScenarioError::Ogon(_)));
    }

    #[test]
    fn ogon_rejects_invalid_references_and_limits_via_validation() {
        let mut doc = sample_document();
        if let Some(scene) = doc.scenes.get_mut("village") {
            scene.next_scenes.push("missing".to_owned());
        }
        // Export bypasses validate() would be bad; to_ogon validates and must fail.
        let err = doc.to_ogon_string().unwrap_err();
        assert_eq!(
            err,
            ScenarioError::UnknownNextSceneReference {
                scene: "village".to_owned(),
                next: "missing".to_owned(),
            }
        );

        let mut doc = sample_document();
        for i in 0..=MAX_VARIABLES {
            doc.variables.insert(
                format!("v{i}"),
                ScenarioVariable {
                    kind: ScenarioVariableKind::Bool,
                    initial: ScenarioValue::Bool(true),
                    description: None,
                },
            );
        }
        let err = doc.to_ogon_string().unwrap_err();
        assert!(matches!(err, ScenarioError::LimitExceeded { .. }));
    }

    #[test]
    fn ogon_round_trip_benchmark_smoke() {
        let doc = sample_document();
        let mut checksum: u64 = 0;
        for _ in 0..64u64 {
            let text = doc.to_ogon_string().expect("export");
            let restored = ScenarioDocument::from_ogon_str(&text).expect("import");
            checksum = checksum.wrapping_add(text.len() as u64);
            checksum = checksum.wrapping_add(restored.scenes.len() as u64);
        }
        assert_eq!(
            checksum,
            64 * ((doc.to_ogon_string().expect("len").len() as u64) + 3)
        );
    }
}
