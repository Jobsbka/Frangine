//! Data-driven dialogue graphs, strict JSON schema 1, and a deterministic runtime state
//! machine for the engine.
//!
//! The module is a headless, zero-dependency model: it owns no renderer, audio, or window
//! state. A [`DialogueGraph`] is loaded from JSON (or built programmatically and validated),
//! a [`DialogueSession`] executes it against a [`DialogueState`] of flags, integer variables,
//! and item counts, and the frontend consumes a cached [`DialogueView`] plus [`DialogueStep`]
//! events/outcomes. UI rendering, portraits, voiced lines, quests, localization, and session
//! persistence are separate tasks; this module is intentionally not an MVP stub.
//!
//! # JSON schema 1
//!
//! The schema is parsed and written exclusively through [`crate::json`]. Documents are strict:
//! duplicate keys, trailing data, malformed numbers, unknown fields, unknown type tags,
//! wrong JSON types, dangling references, invalid names/text, and exceeded limits are
//! rejected with typed [`DialogueError`] values. Linear and choice cycles (including
//! self-loops) are legal, and unreachable nodes are tolerated by [`DialogueGraph::validate`]
//! and JSON round-trips; callers can diagnose them with [`DialogueGraph::unreachable_nodes`]
//! or enforce reachability explicitly with [`DialogueGraph::validate_reachability`]. Every
//! condition and effect is an object
//! tagged by `"type"`; the tag spelling is lower `snake_case`.
//!
//! Top-level fields: `version` (required, must be [`DIALOGUE_SCHEMA_VERSION`]), `start`
//! (required explicit node id; absent, `null`, or empty produces [`DialogueError::MissingStart`],
//! there is no implicit first-node fallback), `title` (optional string or `null`), and `nodes`
//! (required non-empty array in deterministic file order). Node ids are unique.
//!
//! Node fields: required `id`, `speaker`, `lines`; optional `portrait` (`null`/string),
//! `next` (`null`/string), `choices` (array, defaults to empty), and `on_enter` (array of
//! effects, defaults to empty). A node with a non-empty `choices` array must have `next: null`
//! (or omit `next`), because choices define the exit; a linear node (`choices` empty) may use
//! `next` or end the dialogue when `next` is `null`.
//!
//! Choice fields: required `text`; optional `next` (`null` ends the dialogue), `condition`
//! (`null`/object), and `effects` (array, defaults to empty). Choices are repeatable; one-time
//! gating is expressed with flags/conditions and effects.
//!
//! Conditions (`"type"`):
//! - `{"type":"flag","name":"met_elder"}` — optional `"value"` defaults to `true`; `null` or an
//!   omitted field means `true`. The condition holds when the flag equals the value, with an
//!   absent flag read as `false`. `"value":false` is therefore true for false/absent flags.
//! - `{"type":"not","condition":{...}}`
//! - `{"type":"all","conditions":[...]}` — empty `all` is `true`.
//! - `{"type":"any","conditions":[...]}` — empty `any` is `false`.
//! - `{"type":"var_compare","name":"gold","op":"ge","value":10}` — operators are `eq`, `not_eq`,
//!   `lt`, `le`, `gt`, and `ge`; a missing variable reads as `0`.
//! - `{"type":"has_item","name":"rusty_key","count":1}` — optional `count` defaults to `1`;
//!   the condition holds when the item count is at least `count`.
//!
//! Effects (`"type"`):
//! - `{"type":"set_flag","name":"accepted_quest","value":true}`
//! - `{"type":"set_var","name":"gold","value":10}`
//! - `{"type":"add_var","name":"gold","delta":-5}`
//! - `{"type":"give_item","name":"bread","count":1}`
//! - `{"type":"take_item","name":"rusty_key","count":1}`
//! - `{"type":"emit_event","name":"sfx.quest_accepted"}` — emits a [`DialogueEvent`] for the
//!   game layer (sound, quest, animation, door, and so on); it does not mutate state.
//!
//! All integers use the exact JSON integer range `+/-(2^53 - 1)` so document round-trips
//! through the shared `f64` JSON number layer are lossless. Counts are positive `u32` values.
//!
//! A complete valid example:
//!
//! ```json
//! {
//!   "version": 1,
//!   "start": "elder_intro",
//!   "title": "Village elder",
//!   "nodes": [
//!     {
//!       "id": "elder_intro",
//!       "speaker": "Elder",
//!       "portrait": "portraits/elder",
//!       "lines": [
//!         "Welcome, traveler.",
//!         "The road east is dangerous."
//!       ],
//!       "next": null,
//!       "choices": [
//!         {
//!           "text": "I will help.",
//!           "next": "quest_accepted",
//!           "condition": {
//!             "type": "var_compare",
//!             "name": "reputation",
//!             "op": "ge",
//!             "value": 0
//!           },
//!           "effects": [
//!             {"type": "set_flag", "name": "accepted_quest", "value": true},
//!             {"type": "set_var", "name": "reputation", "value": 1},
//!             {"type": "emit_event", "name": "quest.accepted"}
//!           ]
//!         },
//!         {
//!           "text": "I need a key first.",
//!           "next": null,
//!           "condition": {
//!             "type": "all",
//!             "conditions": [
//!               {
//!                 "type": "not",
//!                 "condition": {"type": "flag", "name": "has_met_elder", "value": false}
//!               },
//!               {
//!                 "type": "any",
//!                 "conditions": [
//!                   {"type": "has_item", "name": "rusty_key", "count": 1},
//!                   {"type": "flag", "name": "key_found"}
//!                 ]
//!               }
//!             ]
//!           },
//!           "effects": [
//!             {"type": "take_item", "name": "rusty_key", "count": 1},
//!             {"type": "add_var", "name": "gold", "delta": -5},
//!             {"type": "give_item", "name": "bread", "count": 1}
//!           ]
//!         }
//!       ],
//!       "on_enter": [
//!         {"type": "set_flag", "name": "has_met_elder", "value": true},
//!         {"type": "give_item", "name": "map", "count": 1},
//!         {"type": "emit_event", "name": "sfx.page_open"}
//!       ]
//!     },
//!     {
//!       "id": "quest_accepted",
//!       "speaker": "Elder",
//!       "portrait": null,
//!       "lines": ["Thank you."],
//!       "next": null,
//!       "choices": [],
//!       "on_enter": [
//!         {"type": "add_var", "name": "gold", "delta": 5},
//!         {"type": "emit_event", "name": "sfx.quest_accepted"}
//!       ]
//!     }
//!   ]
//! }
//! ```
//!
//! # Runtime semantics
//!
//! - Entering a node (initial start, `next` transition, or target of a choice) applies its
//!   `on_enter` effects in array order, collecting emitted events in the same order. Choice
//!   effects run first, then the target node's `on_enter` effects.
//! - [`DialogueSession::advance_page`] moves through pages of the current node. On the last
//!   page with choices it returns [`DialogueOutcome::WaitingForChoice`] without mutating
//!   anything. On the last page of a linear node it follows `next` or ends the dialogue.
//! - [`DialogueSession::select_choice`] is accepted only on the last page, with an in-range
//!   index, and an available condition. Unavailable choices return
//!   [`DialogueError::ChoiceUnavailable`]; selections are never hidden from the view, they
//!   are exposed with [`DialogueChoiceView::available`].
//! - [`DialogueSession::view`] returns the cached [`DialogueView`]; reading it never
//!   allocates, applies effects, or emits events. Views are rebuilt only on session actions.
//! - [`DialogueSession::restart`] returns to `start` while preserving the current state (and
//!   re-applies the start node's `on_enter` effects). [`DialogueSession::restart_with_state`]
//!   replaces the state first. Both are transactional and return the events emitted by the
//!   start node's `on_enter` effects.
//! - Every error path is transactional: the session state, cached view, and current node are
//!   left unchanged. State mutations go through [`DialogueState`] methods that validate
//!   names/limits and use checked arithmetic before committing.
//! - All maps are `BTreeMap`s and all lists are ordered, so identical graphs, states, and
//!   action sequences produce identical states, views, and event sequences.
//!
//! # Limits and extension
//!
//! Limits are public constants: [`MAX_DIALOGUE_NODES`], [`MAX_DIALOGUE_CHOICES`],
//! [`MAX_DIALOGUE_LINES`], [`MAX_DIALOGUE_TEXT_CHARS`], [`MAX_DIALOGUE_CONDITION_DEPTH`],
//! [`MAX_DIALOGUE_EFFECTS`], [`MAX_DIALOGUE_VARIABLES`], [`MAX_DIALOGUE_FLAGS`],
//! [`MAX_DIALOGUE_ITEMS`], and [`MAX_DIALOGUE_NAME_CHARS`]. They are initial production guard
//! rails, not a permanent ceiling: new increments may raise them or introduce schema versions
//! while rejecting unknown future versions with [`DialogueError::UnsupportedVersion`].
//!
//! Text (lines, choice text, title) is non-empty, at most [`MAX_DIALOGUE_TEXT_CHARS`] Unicode
//! scalar values, and rejects control characters except line feed (`\n`). Identifiers, names,
//! speaker, portrait, and event names are non-empty, at most [`MAX_DIALOGUE_NAME_CHARS`] scalar
//! values, and reject all control characters.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use crate::json::{self, JsonError, Value as JsonValue};

/// JSON schema version understood by this module.
pub const DIALOGUE_SCHEMA_VERSION: u32 = 1;

/// Maximum number of nodes in one dialogue graph.
pub const MAX_DIALOGUE_NODES: usize = 16_384;

/// Maximum number of choices per node.
pub const MAX_DIALOGUE_CHOICES: usize = 64;

/// Maximum number of text pages (lines) per node.
pub const MAX_DIALOGUE_LINES: usize = 128;

/// Maximum number of Unicode scalar values in one line, choice text, or title.
pub const MAX_DIALOGUE_TEXT_CHARS: usize = 8192;

/// Maximum nesting depth of a condition; the root condition has depth 1.
pub const MAX_DIALOGUE_CONDITION_DEPTH: usize = 64;

/// Maximum number of effects in one `on_enter` list or one choice.
pub const MAX_DIALOGUE_EFFECTS: usize = 128;

/// Maximum number of distinct variables stored in one [`DialogueState`].
pub const MAX_DIALOGUE_VARIABLES: usize = 16_384;

/// Maximum number of distinct flags stored in one [`DialogueState`].
pub const MAX_DIALOGUE_FLAGS: usize = 16_384;

/// Maximum number of distinct items stored in one [`DialogueState`].
pub const MAX_DIALOGUE_ITEMS: usize = 16_384;

/// Maximum number of Unicode scalar values in an id, name, speaker, portrait, or event.
pub const MAX_DIALOGUE_NAME_CHARS: usize = 256;

/// Largest integer that round-trips exactly through the shared `f64` JSON number layer.
const MAX_SAFE_JSON_INTEGER: i64 = 9_007_199_254_740_991;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors produced by dialogue validation, JSON persistence, state, and runtime actions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DialogueError {
    /// The shared JSON parser or writer rejected the text.
    Json(JsonError),
    /// The JSON document has a missing field, wrong type, or invalid structure.
    InvalidJson(String),
    /// An object contains a key not defined by this schema.
    UnknownField {
        /// Object context such as `dialogue graph`, `node 'intro'`, or `condition`.
        context: String,
        /// Rejected key name.
        field: String,
    },
    /// The document schema version is not [`DIALOGUE_SCHEMA_VERSION`].
    UnsupportedVersion(u32),
    /// A graph must contain at least one node.
    EmptyNodes,
    /// A graph exceeds [`MAX_DIALOGUE_NODES`].
    TooManyNodes {
        /// Observed node count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// Two nodes share the same id.
    DuplicateNode(String),
    /// A node id is empty, too long, or contains control characters.
    InvalidNodeId(String),
    /// A node speaker is empty, too long, or contains control characters.
    InvalidSpeaker(String),
    /// A name (variable, flag, item, condition/effect name, portrait, event) is invalid.
    InvalidName(String),
    /// A line, choice text, or title is empty, too long, or contains a disallowed control.
    InvalidText(String),
    /// A node has an empty `lines` array.
    EmptyLines(String),
    /// A graph does not define an explicit, non-empty `start` node.
    MissingStart,
    /// The `start` field references a node id absent from the graph.
    UnknownStart(String),
    /// A session invariant referenced a node id absent from its validated graph.
    UnknownNode(String),
    /// A node `next` or choice `next` references an unknown node id.
    UnknownNext {
        /// Source node containing the reference.
        node: String,
        /// Missing target node id.
        next: String,
    },
    /// Strict reachability reporting found a node not reachable from `start`.
    UnreachableNode(String),
    /// A node defines both `next` and a non-empty `choices` list.
    TransitionConflict {
        /// Offending node id.
        node: String,
    },
    /// A node exceeds [`MAX_DIALOGUE_CHOICES`].
    TooManyChoices {
        /// Node id.
        node: String,
        /// Observed choice count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A node exceeds [`MAX_DIALOGUE_LINES`].
    TooManyLines {
        /// Node id.
        node: String,
        /// Observed line count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// An `on_enter` list or choice effect list exceeds [`MAX_DIALOGUE_EFFECTS`].
    TooManyEffects {
        /// Context such as `on_enter of node 'intro'` or `choice 0 of node 'intro'`.
        context: String,
        /// Observed effect count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A condition is semantically invalid (unknown operator, zero count, unsafe integer, ...).
    InvalidCondition(String),
    /// A condition nesting exceeds [`MAX_DIALOGUE_CONDITION_DEPTH`].
    ConditionTooDeep {
        /// Observed depth (root is depth 1).
        depth: usize,
        /// Configured limit.
        limit: usize,
    },
    /// An effect is semantically invalid (unknown type, zero item count, unsafe integer, ...).
    InvalidEffect(String),
    /// The state flag map would exceed [`MAX_DIALOGUE_FLAGS`].
    TooManyFlags {
        /// Requested map size.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// The state variable map would exceed [`MAX_DIALOGUE_VARIABLES`].
    TooManyVariables {
        /// Requested map size.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// The state item map would exceed [`MAX_DIALOGUE_ITEMS`].
    TooManyItems {
        /// Requested map size.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// `take_item` requested more items than the state holds.
    InsufficientItems {
        /// Item name.
        name: String,
        /// Available count.
        available: u32,
        /// Requested count.
        required: u32,
    },
    /// Checked integer arithmetic overflowed for a variable or item count.
    ArithmeticOverflow(String),
    /// An integer value is outside the exact JSON-safe range (±2^53 - 1).
    IntegerOutOfSafeRange {
        /// Human-readable value context (variable name or field).
        context: String,
        /// Rejected value.
        value: i64,
    },
    /// The operation requires an active dialogue, but the session has ended.
    DialogueEnded,
    /// `select_choice` was called before the last page of the current node.
    NotLastPage {
        /// Current zero-based page index.
        page_index: usize,
        /// Total pages in the current node.
        page_count: usize,
    },
    /// The choice index is outside the current node's choice list.
    InvalidChoiceIndex {
        /// Requested index.
        index: usize,
        /// Current choice count.
        count: usize,
    },
    /// The selected choice's condition is false in the current state.
    ChoiceUnavailable {
        /// Requested choice index.
        index: usize,
    },
    /// A session invariant referenced a page outside the current node's line list.
    PageOutOfRange {
        /// Node id.
        node: String,
        /// Requested zero-based page index.
        page: usize,
    },
}

impl fmt::Display for DialogueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(_)
            | Self::InvalidJson(_)
            | Self::UnknownField { .. }
            | Self::UnsupportedVersion(_) => fmt_schema_error(self, f),
            Self::EmptyNodes
            | Self::TooManyNodes { .. }
            | Self::DuplicateNode(_)
            | Self::InvalidNodeId(_)
            | Self::InvalidSpeaker(_)
            | Self::InvalidName(_)
            | Self::InvalidText(_)
            | Self::EmptyLines(_)
            | Self::MissingStart
            | Self::UnknownStart(_)
            | Self::UnknownNode(_)
            | Self::UnknownNext { .. }
            | Self::UnreachableNode(_)
            | Self::TransitionConflict { .. }
            | Self::TooManyChoices { .. }
            | Self::TooManyLines { .. }
            | Self::TooManyEffects { .. }
            | Self::InvalidCondition(_)
            | Self::ConditionTooDeep { .. }
            | Self::InvalidEffect(_) => fmt_graph_error(self, f),
            Self::TooManyFlags { .. }
            | Self::TooManyVariables { .. }
            | Self::TooManyItems { .. }
            | Self::InsufficientItems { .. }
            | Self::ArithmeticOverflow(_)
            | Self::IntegerOutOfSafeRange { .. } => fmt_state_error(self, f),
            Self::DialogueEnded
            | Self::NotLastPage { .. }
            | Self::InvalidChoiceIndex { .. }
            | Self::ChoiceUnavailable { .. }
            | Self::PageOutOfRange { .. } => fmt_runtime_error(self, f),
        }
    }
}

fn fmt_schema_error(error: &DialogueError, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match error {
        DialogueError::Json(error) => write!(f, "ошибка JSON диалога: {error}"),
        DialogueError::InvalidJson(message) => write!(f, "недопустимый JSON диалога: {message}"),
        DialogueError::UnknownField { context, field } => {
            write!(f, "неизвестное поле диалога '{field}' в {context}")
        }
        DialogueError::UnsupportedVersion(version) => {
            write!(f, "неподдерживаемая версия схемы диалога {version}")
        }
        _ => f.write_str("недопустимая ошибка диалога"),
    }
}

fn fmt_graph_error(error: &DialogueError, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match error {
        DialogueError::EmptyNodes => f.write_str("граф диалога должен содержать хотя бы один узел"),
        DialogueError::TooManyNodes { count, limit } => {
            write!(f, "число узлов диалога {count} превышает максимум {limit}")
        }
        DialogueError::DuplicateNode(id) => write!(f, "повторяющийся ID узла диалога {id:?}"),
        DialogueError::InvalidNodeId(id) => write!(f, "недопустимый ID узла диалога {id:?}"),
        DialogueError::InvalidSpeaker(speaker) => {
            write!(f, "недопустимый говорящий диалога {speaker:?}")
        }
        DialogueError::InvalidName(name) => write!(f, "недопустимое имя диалога {name:?}"),
        DialogueError::InvalidText(message) => write!(f, "недопустимый текст диалога: {message}"),
        DialogueError::EmptyLines(node) => {
            write!(
                f,
                "узел диалога {node:?} должен содержать хотя бы одну строку"
            )
        }
        DialogueError::MissingStart => f.write_str("граф диалога требует явный стартовый узел"),
        DialogueError::UnknownStart(start) => {
            write!(f, "неизвестный стартовый узел диалога {start:?}")
        }
        DialogueError::UnknownNode(node) => write!(f, "неизвестный узел диалога {node:?}"),
        DialogueError::UnknownNext { node, next } => {
            write!(
                f,
                "узел диалога {node:?} ссылается на неизвестный следующий узел {next:?}"
            )
        }
        DialogueError::UnreachableNode(node) => {
            write!(f, "узел диалога {node:?} недостижим из стартового узла")
        }
        DialogueError::TransitionConflict { node } => {
            write!(
                f,
                "узел диалога {node:?} не может одновременно задавать choices и next"
            )
        }
        DialogueError::TooManyChoices { node, count, limit } => {
            write!(
                f,
                "узел диалога {node:?} содержит {count} вариантов выбора, максимум {limit}"
            )
        }
        DialogueError::TooManyLines { node, count, limit } => {
            write!(
                f,
                "узел диалога {node:?} содержит {count} строк, максимум {limit}"
            )
        }
        DialogueError::TooManyEffects {
            context,
            count,
            limit,
        } => write!(f, "{context}: задано {count} эффектов, максимум {limit}"),
        DialogueError::InvalidCondition(message) => {
            write!(f, "недопустимое условие диалога: {message}")
        }
        DialogueError::ConditionTooDeep { depth, limit } => {
            write!(
                f,
                "глубина условия диалога {depth} превышает максимум {limit}"
            )
        }
        DialogueError::InvalidEffect(message) => {
            write!(f, "недопустимый эффект диалога: {message}")
        }
        _ => f.write_str("недопустимая ошибка диалога"),
    }
}

fn fmt_state_error(error: &DialogueError, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match error {
        DialogueError::TooManyFlags { count, limit } => {
            write!(f, "число флагов диалога {count} превышает максимум {limit}")
        }
        DialogueError::TooManyVariables { count, limit } => {
            write!(f, "число переменных диалога {count} превышает максимум {limit}")
        }
        DialogueError::TooManyItems { count, limit } => {
            write!(f, "число предметов диалога {count} превышает максимум {limit}")
        }
        DialogueError::InsufficientItems {
            name,
            available,
            required,
        } => write!(
            f,
            "недостаточно предметов {name:?}: есть {available}, нужно {required}"
        ),
        DialogueError::ArithmeticOverflow(name) => {
            write!(f, "арифметическое переполнение значения состояния диалога для {name:?}")
        }
        DialogueError::IntegerOutOfSafeRange { context, value } => write!(
            f,
            "целое значение диалога для {context:?} выходит за точный безопасный диапазон JSON +/-{MAX_SAFE_JSON_INTEGER}: {value}"
        ),
        _ => f.write_str("недопустимая ошибка диалога"),
    }
}

fn fmt_runtime_error(error: &DialogueError, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match error {
        DialogueError::DialogueEnded => f.write_str("диалог завершён"),
        DialogueError::NotLastPage {
            page_index,
            page_count,
        } => write!(
            f,
            "нельзя выбрать вариант на странице {} из {page_count}; перейдите на последнюю страницу",
            page_index + 1
        ),
        DialogueError::InvalidChoiceIndex { index, count } => {
            write!(
                f,
                "индекс варианта {index} вне диапазона для {count} вариантов"
            )
        }
        DialogueError::ChoiceUnavailable { index } => {
            write!(f, "вариант выбора {index} недоступен")
        }
        DialogueError::PageOutOfRange { node, page } => {
            write!(f, "у узла диалога {node:?} нет страницы {page}")
        }
        _ => f.write_str("недопустимая ошибка диалога"),
    }
}

impl std::error::Error for DialogueError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

impl From<JsonError> for DialogueError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

// ---------------------------------------------------------------------------
// Conditions and effects
// ---------------------------------------------------------------------------

/// Comparison operator used by [`DialogueCondition::VarCompare`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompareOp {
    /// `left == right`.
    Eq,
    /// `left != right`.
    NotEq,
    /// `left < right`.
    Lt,
    /// `left <= right`.
    Le,
    /// `left > right`.
    Gt,
    /// `left >= right`.
    Ge,
}

impl CompareOp {
    /// Lowercase JSON operator spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::NotEq => "not_eq",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text {
            "eq" => Some(Self::Eq),
            "not_eq" => Some(Self::NotEq),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            _ => None,
        }
    }

    fn compare(self, left: i64, right: i64) -> bool {
        match self {
            Self::Eq => left == right,
            Self::NotEq => left != right,
            Self::Lt => left < right,
            Self::Le => left <= right,
            Self::Gt => left > right,
            Self::Ge => left >= right,
        }
    }
}

/// Boolean condition evaluated against a [`DialogueState`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DialogueCondition {
    /// Checks a flag value; `None` means the flag must be `true`.
    Flag {
        /// Flag name.
        name: String,
        /// Expected value; omitted/`None` is equivalent to `Some(true)`.
        value: Option<bool>,
    },
    /// Logical negation of the nested condition.
    Not(Box<DialogueCondition>),
    /// Logical conjunction; an empty list is `true`.
    All(Vec<DialogueCondition>),
    /// Logical disjunction; an empty list is `false`.
    Any(Vec<DialogueCondition>),
    /// Compares an integer variable (absent reads as `0`) with a constant.
    VarCompare {
        /// Variable name.
        name: String,
        /// Comparison operator.
        op: CompareOp,
        /// Right-hand integer constant; must be in the exact JSON integer range.
        value: i64,
    },
    /// Checks that an item count is at least `count` (which must be at least 1).
    HasItem {
        /// Item name.
        name: String,
        /// Required threshold.
        count: u32,
    },
}

impl DialogueCondition {
    /// Validate condition names, thresholds, integer ranges, and nesting depth, then evaluate.
    ///
    /// The root condition has depth 1 and every `Not`/`All`/`Any` child adds one level; deeper
    /// than [`MAX_DIALOGUE_CONDITION_DEPTH`] fails with [`DialogueError::ConditionTooDeep`].
    /// `All`/`Any` short-circuit during evaluation, but validation always visits every branch
    /// so an invalid branch cannot be hidden behind a short-circuit.
    pub fn evaluate(&self, state: &DialogueState) -> Result<bool, DialogueError> {
        validate_condition(self, 1)?;
        Ok(eval_condition(self, state))
    }
}

fn eval_condition(condition: &DialogueCondition, state: &DialogueState) -> bool {
    match condition {
        DialogueCondition::Flag { name, value } => state.flag(name) == value.unwrap_or(true),
        DialogueCondition::Not(inner) => !eval_condition(inner, state),
        DialogueCondition::All(conditions) => {
            conditions.iter().all(|item| eval_condition(item, state))
        }
        DialogueCondition::Any(conditions) => {
            conditions.iter().any(|item| eval_condition(item, state))
        }
        DialogueCondition::VarCompare { name, op, value } => op.compare(state.var(name), *value),
        DialogueCondition::HasItem { name, count } => state.item_count(name) >= *count,
    }
}

/// Side effect applied when entering a node or selecting a choice.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DialogueEffect {
    /// Sets a boolean flag.
    SetFlag {
        /// Flag name.
        name: String,
        /// New flag value.
        value: bool,
    },
    /// Sets an integer variable.
    SetVar {
        /// Variable name.
        name: String,
        /// New value; must be in the exact JSON integer range.
        value: i64,
    },
    /// Adds a delta to a variable using checked arithmetic (absent reads as `0`).
    AddVar {
        /// Variable name.
        name: String,
        /// Signed delta; must be in the exact JSON integer range.
        delta: i64,
    },
    /// Adds items to the inventory.
    GiveItem {
        /// Item name.
        name: String,
        /// Positive count.
        count: u32,
    },
    /// Removes items from the inventory; fails without mutation when insufficient.
    TakeItem {
        /// Item name.
        name: String,
        /// Positive count.
        count: u32,
    },
    /// Emits a named game event through the returned [`DialogueEvent`] list.
    EmitEvent {
        /// Event name.
        name: String,
    },
}

// ---------------------------------------------------------------------------
// Graph data model
// ---------------------------------------------------------------------------

/// One selectable answer on the last page of a node.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DialogueChoice {
    /// Display text (non-empty, at most [`MAX_DIALOGUE_TEXT_CHARS`] scalar values).
    pub text: String,
    /// Target node, or `None` to end the dialogue after applying effects.
    pub next: Option<String>,
    /// Optional availability condition; `None` is always available.
    pub condition: Option<DialogueCondition>,
    /// Effects applied in order before the transition or ending.
    pub effects: Vec<DialogueEffect>,
}

/// One dialogue node with a speaker, one or more text pages, and an exit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DialogueNode {
    /// Unique node id.
    pub id: String,
    /// Speaker display name (non-empty).
    pub speaker: String,
    /// Optional portrait identifier.
    pub portrait: Option<String>,
    /// Text pages shown in order; must contain 1..=[`MAX_DIALOGUE_LINES`] non-empty lines.
    pub lines: Vec<String>,
    /// Linear target after the last page when `choices` is empty; `None` ends the dialogue.
    pub next: Option<String>,
    /// Choices shown on the last page; must be empty when `next` is `Some`.
    pub choices: Vec<DialogueChoice>,
    /// Effects applied in order whenever the node is entered.
    pub on_enter: Vec<DialogueEffect>,
}

/// Validated dialogue graph serialized with strict JSON schema 1.
///
/// Fields are public to support programmatic authored content; call [`DialogueGraph::validate`]
/// (or use [`DialogueGraph::from_json`]) before starting a session. [`DialogueGraph::to_json`]
/// validates first and never emits an invalid document.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DialogueGraph {
    /// Schema version; must equal [`DIALOGUE_SCHEMA_VERSION`].
    pub version: u32,
    /// Explicit start node id; `None` or empty is rejected with [`DialogueError::MissingStart`].
    pub start: Option<String>,
    /// Optional human-readable title.
    pub title: Option<String>,
    /// Nodes in deterministic document order.
    pub nodes: Vec<DialogueNode>,
}

impl DialogueGraph {
    /// Validate schema version, limits, names, text, conditions, effects, and all references.
    ///
    /// Validation is read-only and never leaves partial state. The start node must be explicit;
    /// there is no implicit fallback to the first node. Cycles (linear `next` loops and choice
    /// transitions, including self-loops) are legal, and unreachable nodes are allowed for
    /// compatibility; use [`DialogueGraph::unreachable_nodes`] or
    /// [`DialogueGraph::validate_reachability`] for reachability diagnostics.
    pub fn validate(&self) -> Result<(), DialogueError> {
        if self.version != DIALOGUE_SCHEMA_VERSION {
            return Err(DialogueError::UnsupportedVersion(self.version));
        }
        if self.nodes.is_empty() {
            return Err(DialogueError::EmptyNodes);
        }
        if self.nodes.len() > MAX_DIALOGUE_NODES {
            return Err(DialogueError::TooManyNodes {
                count: self.nodes.len(),
                limit: MAX_DIALOGUE_NODES,
            });
        }
        if let Some(title) = &self.title {
            validate_text(title, "dialogue title")?;
        }

        let mut ids = BTreeSet::new();
        for node in &self.nodes {
            validate_node_id(&node.id)?;
            if !ids.insert(node.id.clone()) {
                return Err(DialogueError::DuplicateNode(node.id.clone()));
            }
        }

        match self.start.as_deref() {
            None | Some("") => return Err(DialogueError::MissingStart),
            Some(start) if !ids.contains(start) => {
                return Err(DialogueError::UnknownStart(start.to_owned()));
            }
            Some(_) => {}
        }

        for node in &self.nodes {
            validate_node(node, &ids)?;
        }

        Ok(())
    }

    /// Return node ids not reachable from `start` through `next` and choice targets.
    ///
    /// This is a deterministic read-only BFS diagnostic in document order. It does not modify
    /// the graph and is not part of [`DialogueGraph::validate`]; cycles (including self-loops)
    /// are handled naturally by the visited set. If `start` is missing or empty every node is
    /// reported as unreachable. For a strict validation error use
    /// [`DialogueGraph::validate_reachability`].
    #[must_use]
    pub fn unreachable_nodes(&self) -> Vec<String> {
        let reachable = collect_reachable(self, self.start.as_deref());
        let mut seen = BTreeSet::new();
        let mut unreachable = Vec::new();
        for node in &self.nodes {
            if !reachable.contains(&node.id) && seen.insert(node.id.as_str()) {
                unreachable.push(node.id.clone());
            }
        }
        unreachable
    }

    /// Validate the graph normally and reject the first unreachable node.
    ///
    /// This strict reachability check is opt-in and is not called by [`DialogueGraph::validate`],
    /// [`DialogueGraph::from_json`], [`DialogueGraph::to_json`], or [`DialogueSession`]. On a
    /// structurally invalid graph the regular validation error is returned first; otherwise the
    /// first unreachable node in document order produces [`DialogueError::UnreachableNode`].
    pub fn validate_reachability(&self) -> Result<(), DialogueError> {
        self.validate()?;
        self.unreachable_nodes()
            .into_iter()
            .next()
            .map_or(Ok(()), |node| Err(DialogueError::UnreachableNode(node)))
    }

    /// Parse a strict schema-1 JSON string transactionally.
    ///
    /// Unknown fields, unknown type tags, wrong JSON types, missing required fields, invalid
    /// names/text, bad references, and exceeded limits are rejected with [`DialogueError`].
    pub fn from_json(text: &str) -> Result<Self, DialogueError> {
        let document = json::parse(text)?;
        parse_graph(&document)
    }

    /// Serialize to deterministic, pretty-printed schema-1 JSON.
    ///
    /// The graph is validated first; an invalid graph returns the validation error instead of
    /// writing a document that could not be loaded back.
    pub fn to_json(&self) -> Result<String, DialogueError> {
        self.validate()?;
        let document = graph_to_json_value(self)?;
        Ok(json::to_string_pretty(&document)?)
    }
}

fn collect_reachable(graph: &DialogueGraph, start: Option<&str>) -> BTreeSet<String> {
    let mut reachable = BTreeSet::new();
    let mut queue = VecDeque::new();
    if let Some(start) = start {
        if !start.is_empty() {
            reachable.insert(start.to_owned());
            queue.push_back(start.to_owned());
        }
    }
    while let Some(id) = queue.pop_front() {
        let Some(node) = find_node(graph, &id) else {
            continue;
        };
        if let Some(next) = &node.next {
            if reachable.insert(next.clone()) {
                queue.push_back(next.clone());
            }
        }
        for choice in &node.choices {
            if let Some(next) = &choice.next {
                if reachable.insert(next.clone()) {
                    queue.push_back(next.clone());
                }
            }
        }
    }
    reachable
}

fn validate_node_id(id: &str) -> Result<(), DialogueError> {
    if is_valid_name(id) {
        Ok(())
    } else {
        Err(DialogueError::InvalidNodeId(id.to_owned()))
    }
}

fn validate_name(name: &str) -> Result<(), DialogueError> {
    if is_valid_name(name) {
        Ok(())
    } else {
        Err(DialogueError::InvalidName(name.to_owned()))
    }
}

fn is_valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.chars().count() <= MAX_DIALOGUE_NAME_CHARS
        && !name.chars().any(char::is_control)
}

fn validate_text(text: &str, context: &str) -> Result<(), DialogueError> {
    if text.is_empty() {
        return Err(DialogueError::InvalidText(format!(
            "{context}: пустое значение"
        )));
    }
    let count = text.chars().count();
    if count > MAX_DIALOGUE_TEXT_CHARS {
        return Err(DialogueError::InvalidText(format!(
            "{context} содержит {count} символов, максимум {MAX_DIALOGUE_TEXT_CHARS}"
        )));
    }
    if let Some(ch) = text.chars().find(|ch| ch.is_control() && *ch != '\n') {
        return Err(DialogueError::InvalidText(format!(
            "{context} содержит недопустимый управляющий символ U+{:04X}",
            ch as u32
        )));
    }
    Ok(())
}

fn validate_node(node: &DialogueNode, ids: &BTreeSet<String>) -> Result<(), DialogueError> {
    if !is_valid_name(&node.speaker) {
        return Err(DialogueError::InvalidSpeaker(node.speaker.clone()));
    }
    if let Some(portrait) = &node.portrait {
        validate_name(portrait)?;
    }
    if node.lines.is_empty() {
        return Err(DialogueError::EmptyLines(node.id.clone()));
    }
    if node.lines.len() > MAX_DIALOGUE_LINES {
        return Err(DialogueError::TooManyLines {
            node: node.id.clone(),
            count: node.lines.len(),
            limit: MAX_DIALOGUE_LINES,
        });
    }
    for (index, line) in node.lines.iter().enumerate() {
        validate_text(line, &format!("node '{}' line {index}", node.id))?;
    }
    if let Some(next) = &node.next {
        if !ids.contains(next) {
            return Err(DialogueError::UnknownNext {
                node: node.id.clone(),
                next: next.clone(),
            });
        }
        if !node.choices.is_empty() {
            return Err(DialogueError::TransitionConflict {
                node: node.id.clone(),
            });
        }
    }
    if node.choices.len() > MAX_DIALOGUE_CHOICES {
        return Err(DialogueError::TooManyChoices {
            node: node.id.clone(),
            count: node.choices.len(),
            limit: MAX_DIALOGUE_CHOICES,
        });
    }
    for (index, choice) in node.choices.iter().enumerate() {
        validate_text(
            &choice.text,
            &format!("choice {index} of node '{}'", node.id),
        )?;
        if let Some(condition) = &choice.condition {
            validate_condition(condition, 1)?;
        }
        validate_effects(
            &choice.effects,
            &format!("choice {index} of node '{}'", node.id),
        )?;
        if let Some(next) = &choice.next {
            if !ids.contains(next) {
                return Err(DialogueError::UnknownNext {
                    node: node.id.clone(),
                    next: next.clone(),
                });
            }
        }
    }
    validate_effects(&node.on_enter, &format!("on_enter of node '{}'", node.id))?;
    Ok(())
}

fn validate_condition(condition: &DialogueCondition, depth: usize) -> Result<(), DialogueError> {
    if depth > MAX_DIALOGUE_CONDITION_DEPTH {
        return Err(DialogueError::ConditionTooDeep {
            depth,
            limit: MAX_DIALOGUE_CONDITION_DEPTH,
        });
    }
    match condition {
        DialogueCondition::Flag { name, .. } => validate_name(name),
        DialogueCondition::Not(inner) => validate_condition(inner, depth + 1),
        DialogueCondition::All(conditions) | DialogueCondition::Any(conditions) => {
            for item in conditions {
                validate_condition(item, depth + 1)?;
            }
            Ok(())
        }
        DialogueCondition::VarCompare { name, value, .. } => {
            validate_name(name)?;
            // NaN/Inf protection: JSON numbers are parsed as f64; ensure the i64 value
            // is within the exact safe round-trip range so that subsequent f64↔i64
            // conversions in state arithmetic cannot produce non-finite values.
            if *value > MAX_SAFE_JSON_INTEGER || *value < -MAX_SAFE_JSON_INTEGER {
                return Err(DialogueError::InvalidCondition(format!(
                    "var_compare value {value} is outside the exact JSON integer range"
                )));
            }
            Ok(())
        }
        DialogueCondition::HasItem { name, count } => {
            validate_name(name)?;
            if *count == 0 {
                Err(DialogueError::InvalidCondition(
                    "has_item count must be at least 1".to_owned(),
                ))
            } else {
                Ok(())
            }
        }
    }
}

fn validate_effects(effects: &[DialogueEffect], context: &str) -> Result<(), DialogueError> {
    if effects.len() > MAX_DIALOGUE_EFFECTS {
        return Err(DialogueError::TooManyEffects {
            context: context.to_owned(),
            count: effects.len(),
            limit: MAX_DIALOGUE_EFFECTS,
        });
    }
    for effect in effects {
        validate_effect(effect)?;
    }
    Ok(())
}

fn validate_effect(effect: &DialogueEffect) -> Result<(), DialogueError> {
    match effect {
        DialogueEffect::SetFlag { name, .. } | DialogueEffect::EmitEvent { name } => {
            validate_name(name)
        }
        DialogueEffect::SetVar { name, value } => {
            validate_name(name)?;
            validate_effect_integer(*value, "set_var value")
        }
        DialogueEffect::AddVar { name, delta } => {
            validate_name(name)?;
            validate_effect_integer(*delta, "add_var delta")
        }
        DialogueEffect::GiveItem { name, count } | DialogueEffect::TakeItem { name, count } => {
            validate_name(name)?;
            if *count == 0 {
                Err(DialogueError::InvalidEffect(
                    "item effect count must be at least 1".to_owned(),
                ))
            } else {
                Ok(())
            }
        }
    }
}

fn validate_effect_integer(value: i64, context: &str) -> Result<(), DialogueError> {
    if is_safe_json_integer(value) {
        Ok(())
    } else {
        Err(DialogueError::InvalidEffect(format!(
            "{context} {value} is outside the exact JSON integer range"
        )))
    }
}

fn validate_state_integer(value: i64, name: &str) -> Result<(), DialogueError> {
    if is_safe_json_integer(value) {
        Ok(())
    } else {
        Err(DialogueError::IntegerOutOfSafeRange {
            context: name.to_owned(),
            value,
        })
    }
}

fn is_safe_json_integer(value: i64) -> bool {
    (-MAX_SAFE_JSON_INTEGER..=MAX_SAFE_JSON_INTEGER).contains(&value)
}

// ---------------------------------------------------------------------------
// Runtime state, views, and session types
// ---------------------------------------------------------------------------

/// Mutable dialogue state: flags, integer variables, and item counts.
///
/// Fields are private so every mutation goes through validated methods. An absent flag reads
/// as `false`, an absent variable as `0`, and an absent item as `0`. Maps are `BTreeMap`s for
/// deterministic ordering. Every method validates before mutating, so errors leave the state
/// unchanged.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DialogueState {
    flags: BTreeMap<String, bool>,
    vars: BTreeMap<String, i64>,
    items: BTreeMap<String, u32>,
}

impl DialogueState {
    /// Create an empty state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Read-only view of all flags.
    #[must_use]
    pub fn flags(&self) -> &BTreeMap<String, bool> {
        &self.flags
    }

    /// Read-only view of all variables.
    #[must_use]
    pub fn vars(&self) -> &BTreeMap<String, i64> {
        &self.vars
    }

    /// Read-only view of all items with positive counts.
    #[must_use]
    pub fn items(&self) -> &BTreeMap<String, u32> {
        &self.items
    }

    /// Return a flag value, or `false` when absent.
    #[must_use]
    pub fn flag(&self, name: &str) -> bool {
        self.flags.get(name).copied().unwrap_or(false)
    }

    /// Set a flag, enforcing name validity and [`MAX_DIALOGUE_FLAGS`].
    pub fn set_flag(&mut self, name: &str, value: bool) -> Result<(), DialogueError> {
        validate_name(name)?;
        let is_new = !self.flags.contains_key(name);
        if is_new && self.flags.len() >= MAX_DIALOGUE_FLAGS {
            return Err(DialogueError::TooManyFlags {
                count: self.flags.len() + 1,
                limit: MAX_DIALOGUE_FLAGS,
            });
        }
        self.flags.insert(name.to_owned(), value);
        Ok(())
    }

    /// Return a variable value, or `0` when absent.
    #[must_use]
    pub fn var(&self, name: &str) -> i64 {
        self.vars.get(name).copied().unwrap_or(0)
    }

    /// Set a variable, enforcing name validity, the exact JSON-safe integer range, and
    /// [`MAX_DIALOGUE_VARIABLES`].
    pub fn set_var(&mut self, name: &str, value: i64) -> Result<(), DialogueError> {
        validate_name(name)?;
        validate_state_integer(value, name)?;
        let is_new = !self.vars.contains_key(name);
        if is_new && self.vars.len() >= MAX_DIALOGUE_VARIABLES {
            return Err(DialogueError::TooManyVariables {
                count: self.vars.len() + 1,
                limit: MAX_DIALOGUE_VARIABLES,
            });
        }
        self.vars.insert(name.to_owned(), value);
        Ok(())
    }

    /// Add `delta` to a variable using checked arithmetic, starting from `0` when absent.
    ///
    /// The resulting value is stored even when it is `0`. Overflow returns
    /// [`DialogueError::ArithmeticOverflow`] and values outside the exact JSON-safe integer
    /// range return [`DialogueError::IntegerOutOfSafeRange`], both without mutation.
    pub fn add_var(&mut self, name: &str, delta: i64) -> Result<(), DialogueError> {
        validate_name(name)?;
        let current = self.var(name);
        let next = current
            .checked_add(delta)
            .ok_or_else(|| DialogueError::ArithmeticOverflow(name.to_owned()))?;
        validate_state_integer(next, name)?;
        let is_new = !self.vars.contains_key(name);
        if is_new && self.vars.len() >= MAX_DIALOGUE_VARIABLES {
            return Err(DialogueError::TooManyVariables {
                count: self.vars.len() + 1,
                limit: MAX_DIALOGUE_VARIABLES,
            });
        }
        self.vars.insert(name.to_owned(), next);
        Ok(())
    }

    /// Return an item count, or `0` when absent.
    #[must_use]
    pub fn item_count(&self, name: &str) -> u32 {
        self.items.get(name).copied().unwrap_or(0)
    }

    /// Add items, enforcing name validity, [`MAX_DIALOGUE_ITEMS`], and checked arithmetic.
    ///
    /// A zero count is a validated no-op that does not create an entry.
    pub fn give_item(&mut self, name: &str, count: u32) -> Result<(), DialogueError> {
        validate_name(name)?;
        if count == 0 {
            return Ok(());
        }
        let current = self.item_count(name);
        let next = current
            .checked_add(count)
            .ok_or_else(|| DialogueError::ArithmeticOverflow(name.to_owned()))?;
        let is_new = !self.items.contains_key(name);
        if is_new && self.items.len() >= MAX_DIALOGUE_ITEMS {
            return Err(DialogueError::TooManyItems {
                count: self.items.len() + 1,
                limit: MAX_DIALOGUE_ITEMS,
            });
        }
        self.items.insert(name.to_owned(), next);
        Ok(())
    }

    /// Remove items, failing with [`DialogueError::InsufficientItems`] when the count is lower
    /// than requested. Entries are removed when their count reaches zero.
    ///
    /// A zero count is a validated no-op. Errors leave the state unchanged.
    pub fn take_item(&mut self, name: &str, count: u32) -> Result<(), DialogueError> {
        validate_name(name)?;
        if count == 0 {
            return Ok(());
        }
        let available = self.item_count(name);
        if available < count {
            return Err(DialogueError::InsufficientItems {
                name: name.to_owned(),
                available,
                required: count,
            });
        }
        let remaining = available - count;
        if remaining == 0 {
            self.items.remove(name);
        } else {
            self.items.insert(name.to_owned(), remaining);
        }
        Ok(())
    }
}

/// Game-facing event emitted by [`DialogueEffect::EmitEvent`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DialogueEvent {
    /// Event name from the effect.
    pub name: String,
}

/// Resulting lifecycle state after a session action.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DialogueOutcome {
    /// The dialogue is active and can advance further (more pages, or a linear exit).
    Continue,
    /// The last page of the current node is shown and it has choices awaiting selection.
    WaitingForChoice,
    /// The dialogue has ended; `node` is the last active node id when known.
    Ended {
        /// Last active node id.
        node: Option<String>,
    },
}

/// A choice rendered in the cached dialogue view.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DialogueChoiceView {
    /// Zero-based index accepted by [`DialogueSession::select_choice`].
    pub index: usize,
    /// Choice display text.
    pub text: String,
    /// Whether the choice condition currently passes.
    pub available: bool,
}

/// Cached, read-only snapshot for UI rendering.
///
/// The view contains all choices of the current node (with availability) on every page; a
/// frontend should display them when [`DialogueView::is_last_page`] is `true`. Reading
/// [`DialogueSession::view`] returns a reference to this cached value without allocating.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DialogueView {
    /// Current node id.
    pub node_id: String,
    /// Current speaker name.
    pub speaker: String,
    /// Optional portrait identifier.
    pub portrait: Option<String>,
    /// Zero-based index of the current text page.
    pub page_index: usize,
    /// Total number of pages in the current node.
    pub page_count: usize,
    /// Text of the current page.
    pub text: String,
    /// Choices of the current node, in declaration order with evaluated availability.
    pub choices: Vec<DialogueChoiceView>,
    /// Whether `page_index` is the last page of the node.
    pub is_last_page: bool,
}

/// Result of an [`DialogueSession::advance_page`] or [`DialogueSession::select_choice`] action.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DialogueStep {
    /// Events emitted in deterministic order during this action only.
    pub events: Vec<DialogueEvent>,
    /// Lifecycle state after the action.
    pub outcome: DialogueOutcome,
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------

/// Deterministic dialogue runtime over an owned, validated [`DialogueGraph`].
///
/// The session caches one [`DialogueView`] and rebuilds it only when an action changes the
/// current page, node, or state. Every fallible action is transactional: errors leave the
/// state, view, and current node unchanged.
#[derive(Clone, Debug)]
pub struct DialogueSession {
    graph: DialogueGraph,
    state: DialogueState,
    view: Option<DialogueView>,
}

impl DialogueSession {
    /// Validate `graph`, enter its explicit `start` node, apply its `on_enter` effects, and
    /// cache page 0's view.
    ///
    /// Returns the session together with events emitted by the start node's `on_enter`
    /// effects. Fails without leaking partial state if validation or any start `on_enter`
    /// effect fails (for example `take_item` without enough items or a state limit).
    pub fn new(
        graph: DialogueGraph,
        initial_state: DialogueState,
    ) -> Result<(Self, Vec<DialogueEvent>), DialogueError> {
        graph.validate()?;
        let mut state = initial_state;
        let mut events = Vec::new();
        let view = build_start_view(&graph, &mut state, &mut events)?;
        Ok((
            Self {
                graph,
                state,
                view: Some(view),
            },
            events,
        ))
    }

    /// Borrow the cached view for the current page, or `None` after the dialogue ended.
    ///
    /// This performs no allocation and has no side effects.
    #[must_use]
    pub fn view(&self) -> Option<&DialogueView> {
        self.view.as_ref()
    }

    /// Borrow the current dialogue state.
    #[must_use]
    pub fn state(&self) -> &DialogueState {
        &self.state
    }

    /// Borrow the owned validated graph.
    #[must_use]
    pub fn graph(&self) -> &DialogueGraph {
        &self.graph
    }

    /// Current node id, or `None` after the dialogue ended.
    #[must_use]
    pub fn node_id(&self) -> Option<&str> {
        self.view.as_ref().map(|view| view.node_id.as_str())
    }

    /// Whether the dialogue has ended.
    #[must_use]
    pub fn is_ended(&self) -> bool {
        self.view.is_none()
    }

    /// Whether the current view is on the node's last page and the node has choices.
    #[must_use]
    pub fn is_awaiting_choice(&self) -> bool {
        self.view
            .as_ref()
            .is_some_and(|view| view.is_last_page && !view.choices.is_empty())
    }

    /// Advance to the next text page, follow a linear `next`, or finish the dialogue.
    ///
    /// On the last page with choices this returns [`DialogueOutcome::WaitingForChoice`] with
    /// no events and no mutation. Otherwise crossing a node boundary applies the target
    /// node's `on_enter` effects transactionally. Returns [`DialogueError::DialogueEnded`] if
    /// the dialogue has already ended.
    pub fn advance_page(&mut self) -> Result<DialogueStep, DialogueError> {
        let current = self.view.as_ref().ok_or(DialogueError::DialogueEnded)?;
        let node_id = current.node_id.clone();
        let page_index = current.page_index;
        let node = find_node(&self.graph, &node_id)
            .ok_or_else(|| DialogueError::UnknownNode(node_id.clone()))?;
        if page_index + 1 < node.lines.len() {
            let new_view = build_view(node, page_index + 1, &self.state)?;
            let outcome = outcome_for_view(&new_view);
            self.view = Some(new_view);
            return Ok(DialogueStep {
                events: Vec::new(),
                outcome,
            });
        }
        if !node.choices.is_empty() {
            return Ok(DialogueStep {
                events: Vec::new(),
                outcome: DialogueOutcome::WaitingForChoice,
            });
        }
        let Some(next_id) = node.next.clone() else {
            self.view = None;
            return Ok(DialogueStep {
                events: Vec::new(),
                outcome: DialogueOutcome::Ended {
                    node: Some(node_id),
                },
            });
        };
        let next_node =
            find_node(&self.graph, &next_id).ok_or_else(|| DialogueError::UnknownNext {
                node: node_id.clone(),
                next: next_id.clone(),
            })?;
        let mut next_state = self.state.clone();
        let mut events = Vec::new();
        apply_effects(&next_node.on_enter, &mut next_state, &mut events)?;
        let new_view = build_view(next_node, 0, &next_state)?;
        let outcome = outcome_for_view(&new_view);
        self.state = next_state;
        self.view = Some(new_view);
        Ok(DialogueStep { events, outcome })
    }

    /// Select a choice on the last page, apply its effects, and follow its transition.
    ///
    /// Error precedence: [`DialogueError::DialogueEnded`], then
    /// [`DialogueError::NotLastPage`], then [`DialogueError::InvalidChoiceIndex`], then
    /// [`DialogueError::ChoiceUnavailable`], then transactional effect/transition errors. No
    /// error mutates the session state or cached view.
    pub fn select_choice(&mut self, index: usize) -> Result<DialogueStep, DialogueError> {
        let current = self.view.as_ref().ok_or(DialogueError::DialogueEnded)?;
        let node_id = current.node_id.clone();
        let page_index = current.page_index;
        let node = find_node(&self.graph, &node_id)
            .ok_or_else(|| DialogueError::UnknownNode(node_id.clone()))?;
        if page_index + 1 != node.lines.len() {
            return Err(DialogueError::NotLastPage {
                page_index,
                page_count: node.lines.len(),
            });
        }
        let count = node.choices.len();
        if index >= count {
            return Err(DialogueError::InvalidChoiceIndex { index, count });
        }
        let choice = &node.choices[index];
        let available = match &choice.condition {
            Some(condition) => condition.evaluate(&self.state)?,
            None => true,
        };
        if !available {
            return Err(DialogueError::ChoiceUnavailable { index });
        }
        let next_target = choice.next.clone();
        let mut next_state = self.state.clone();
        let mut events = Vec::new();
        apply_effects(&choice.effects, &mut next_state, &mut events)?;
        let Some(target) = next_target else {
            let outcome = DialogueOutcome::Ended {
                node: Some(node_id),
            };
            self.state = next_state;
            self.view = None;
            return Ok(DialogueStep { events, outcome });
        };
        let target_node =
            find_node(&self.graph, &target).ok_or_else(|| DialogueError::UnknownNext {
                node: node_id.clone(),
                next: target.clone(),
            })?;
        apply_effects(&target_node.on_enter, &mut next_state, &mut events)?;
        let new_view = build_view(target_node, 0, &next_state)?;
        let outcome = outcome_for_view(&new_view);
        self.state = next_state;
        self.view = Some(new_view);
        Ok(DialogueStep { events, outcome })
    }

    /// Restart from the `start` node while preserving the current state.
    ///
    /// The start node's `on_enter` effects are applied again to the preserved state and their
    /// events are returned. The action is transactional; an error leaves the session intact.
    pub fn restart(&mut self) -> Result<Vec<DialogueEvent>, DialogueError> {
        let state = self.state.clone();
        self.restart_with_state(state)
    }

    /// Restart from the `start` node with a replacement state.
    ///
    /// On success the old state is replaced and the returned events come from the start
    /// node's `on_enter` effects. On error the old state, view, and node remain unchanged.
    pub fn restart_with_state(
        &mut self,
        state: DialogueState,
    ) -> Result<Vec<DialogueEvent>, DialogueError> {
        let mut next_state = state;
        let mut events = Vec::new();
        let view = build_start_view(&self.graph, &mut next_state, &mut events)?;
        self.state = next_state;
        self.view = Some(view);
        Ok(events)
    }
}

fn start_node_id(graph: &DialogueGraph) -> Result<String, DialogueError> {
    match graph.start.as_deref() {
        Some(id) if !id.is_empty() => Ok(id.to_owned()),
        _ => Err(DialogueError::MissingStart),
    }
}

fn find_node<'a>(graph: &'a DialogueGraph, id: &str) -> Option<&'a DialogueNode> {
    graph.nodes.iter().find(|node| node.id == id)
}

fn build_start_view(
    graph: &DialogueGraph,
    state: &mut DialogueState,
    events: &mut Vec<DialogueEvent>,
) -> Result<DialogueView, DialogueError> {
    let start_id = start_node_id(graph)?;
    let node =
        find_node(graph, &start_id).ok_or_else(|| DialogueError::UnknownStart(start_id.clone()))?;
    apply_effects(&node.on_enter, state, events)?;
    build_view(node, 0, state)
}

fn build_view(
    node: &DialogueNode,
    page_index: usize,
    state: &DialogueState,
) -> Result<DialogueView, DialogueError> {
    let page_count = node.lines.len();
    let text = node
        .lines
        .get(page_index)
        .ok_or_else(|| DialogueError::PageOutOfRange {
            node: node.id.clone(),
            page: page_index,
        })?;
    let mut choices = Vec::with_capacity(node.choices.len());
    for (index, choice) in node.choices.iter().enumerate() {
        let available = match &choice.condition {
            Some(condition) => condition.evaluate(state)?,
            None => true,
        };
        choices.push(DialogueChoiceView {
            index,
            text: choice.text.clone(),
            available,
        });
    }
    Ok(DialogueView {
        node_id: node.id.clone(),
        speaker: node.speaker.clone(),
        portrait: node.portrait.clone(),
        page_index,
        page_count,
        text: text.clone(),
        choices,
        is_last_page: page_index + 1 == page_count,
    })
}

fn outcome_for_view(view: &DialogueView) -> DialogueOutcome {
    if view.is_last_page && !view.choices.is_empty() {
        DialogueOutcome::WaitingForChoice
    } else {
        DialogueOutcome::Continue
    }
}

fn apply_effects(
    effects: &[DialogueEffect],
    state: &mut DialogueState,
    events: &mut Vec<DialogueEvent>,
) -> Result<(), DialogueError> {
    for effect in effects {
        apply_effect(effect, state, events)?;
    }
    Ok(())
}

fn apply_effect(
    effect: &DialogueEffect,
    state: &mut DialogueState,
    events: &mut Vec<DialogueEvent>,
) -> Result<(), DialogueError> {
    match effect {
        DialogueEffect::SetFlag { name, value } => state.set_flag(name, *value),
        DialogueEffect::SetVar { name, value } => state.set_var(name, *value),
        DialogueEffect::AddVar { name, delta } => state.add_var(name, *delta),
        DialogueEffect::GiveItem { name, count } => state.give_item(name, *count),
        DialogueEffect::TakeItem { name, count } => state.take_item(name, *count),
        DialogueEffect::EmitEvent { name } => {
            validate_name(name)?;
            events.push(DialogueEvent { name: name.clone() });
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// JSON parsing
// ---------------------------------------------------------------------------

fn invalid_json(message: impl Into<String>) -> DialogueError {
    DialogueError::InvalidJson(message.into())
}

fn check_object_keys(
    value: &JsonValue,
    allowed: &[&str],
    context: &str,
) -> Result<(), DialogueError> {
    let entries = value
        .as_object()
        .ok_or_else(|| invalid_json(format!("{context} must be an object")))?;
    for (key, _) in entries {
        if !allowed.contains(&key.as_str()) {
            return Err(DialogueError::UnknownField {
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
) -> Result<&'a JsonValue, DialogueError> {
    value
        .get(key)
        .ok_or_else(|| invalid_json(format!("missing field '{key}' in {context}")))
}

fn required_string(value: &JsonValue, key: &str, context: &str) -> Result<String, DialogueError> {
    let field = required_field(value, key, context)?;
    field
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| invalid_json(format!("field '{key}' in {context} must be a string")))
}

fn optional_string(
    value: &JsonValue,
    key: &str,
    context: &str,
) -> Result<Option<String>, DialogueError> {
    match value.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(invalid_json(format!(
            "field '{key}' in {context} must be a string or null"
        ))),
    }
}

fn json_u32_exact(value: &JsonValue) -> Option<u32> {
    match value {
        JsonValue::Number(number)
            if number.is_finite()
                && *number >= 0.0
                && *number <= f64::from(u32::MAX)
                && number.fract() == 0.0 =>
        {
            Some(*number as u32)
        }
        _ => None,
    }
}

fn json_i64_safe(value: &JsonValue) -> Option<i64> {
    let JsonValue::Number(number) = value else {
        return None;
    };
    if !number.is_finite() || number.fract() != 0.0 {
        return None;
    }
    let limit = MAX_SAFE_JSON_INTEGER as f64;
    if *number < -limit || *number > limit {
        return None;
    }
    Some(*number as i64)
}

fn parse_graph(document: &JsonValue) -> Result<DialogueGraph, DialogueError> {
    check_object_keys(
        document,
        &["version", "start", "title", "nodes"],
        "dialogue graph",
    )?;
    let version_value = required_field(document, "version", "dialogue graph")?;
    if !matches!(version_value, JsonValue::Number(_)) {
        return Err(invalid_json(
            "field 'version' in dialogue graph must be a number",
        ));
    }
    let version = json_u32_exact(version_value).ok_or_else(|| {
        invalid_json("field 'version' in dialogue graph must be a non-negative 32-bit integer")
    })?;
    if version != DIALOGUE_SCHEMA_VERSION {
        return Err(DialogueError::UnsupportedVersion(version));
    }
    let start = optional_string(document, "start", "dialogue graph")?;
    let title = optional_string(document, "title", "dialogue graph")?;
    let nodes_value = required_field(document, "nodes", "dialogue graph")?;
    let nodes_array = nodes_value
        .as_array()
        .ok_or_else(|| invalid_json("field 'nodes' in dialogue graph must be an array"))?;
    if nodes_array.len() > MAX_DIALOGUE_NODES {
        return Err(DialogueError::TooManyNodes {
            count: nodes_array.len(),
            limit: MAX_DIALOGUE_NODES,
        });
    }
    let mut nodes = Vec::with_capacity(nodes_array.len());
    for (index, item) in nodes_array.iter().enumerate() {
        let context = format!("node at index {index}");
        nodes.push(parse_node(item, &context)?);
    }
    let graph = DialogueGraph {
        version,
        start,
        title,
        nodes,
    };
    graph.validate()?;
    Ok(graph)
}

fn parse_node(value: &JsonValue, context: &str) -> Result<DialogueNode, DialogueError> {
    check_object_keys(
        value,
        &[
            "id", "speaker", "portrait", "lines", "next", "choices", "on_enter",
        ],
        context,
    )?;
    let id = required_string(value, "id", context)?;
    let node_context = format!("node '{id}'");
    let speaker = required_string(value, "speaker", &node_context)?;
    let portrait = optional_string(value, "portrait", &node_context)?;
    let lines = parse_lines(value, &id, &node_context)?;
    let next = optional_string(value, "next", &node_context)?;
    let choices = parse_choices(value, &id, &node_context)?;
    let on_enter = parse_node_effects(value, &id, &node_context)?;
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

fn parse_lines(
    value: &JsonValue,
    node_id: &str,
    context: &str,
) -> Result<Vec<String>, DialogueError> {
    let lines_value = required_field(value, "lines", context)?;
    let lines_array = lines_value
        .as_array()
        .ok_or_else(|| invalid_json(format!("field 'lines' in {context} must be an array")))?;
    if lines_array.len() > MAX_DIALOGUE_LINES {
        return Err(DialogueError::TooManyLines {
            node: node_id.to_owned(),
            count: lines_array.len(),
            limit: MAX_DIALOGUE_LINES,
        });
    }
    let mut lines = Vec::with_capacity(lines_array.len());
    for (index, line) in lines_array.iter().enumerate() {
        let text = line
            .as_str()
            .ok_or_else(|| invalid_json(format!("line {index} in {context} must be a string")))?;
        lines.push(text.to_owned());
    }
    Ok(lines)
}

fn parse_choices(
    value: &JsonValue,
    node_id: &str,
    context: &str,
) -> Result<Vec<DialogueChoice>, DialogueError> {
    let Some(choices_value) = value.get("choices") else {
        return Ok(Vec::new());
    };
    let choices_array = choices_value
        .as_array()
        .ok_or_else(|| invalid_json(format!("field 'choices' in {context} must be an array")))?;
    if choices_array.len() > MAX_DIALOGUE_CHOICES {
        return Err(DialogueError::TooManyChoices {
            node: node_id.to_owned(),
            count: choices_array.len(),
            limit: MAX_DIALOGUE_CHOICES,
        });
    }
    let mut choices = Vec::with_capacity(choices_array.len());
    for (index, item) in choices_array.iter().enumerate() {
        let choice_context = format!("choice {index} of {context}");
        choices.push(parse_choice(item, node_id, index, &choice_context)?);
    }
    Ok(choices)
}

fn parse_choice(
    value: &JsonValue,
    node_id: &str,
    choice_index: usize,
    context: &str,
) -> Result<DialogueChoice, DialogueError> {
    check_object_keys(value, &["text", "next", "condition", "effects"], context)?;
    let text = required_string(value, "text", context)?;
    let next = optional_string(value, "next", context)?;
    let condition = match value.get("condition") {
        None | Some(JsonValue::Null) => None,
        Some(item) => Some(parse_condition(item, 1)?),
    };
    let effects = parse_choice_effects(value, node_id, choice_index, context)?;
    Ok(DialogueChoice {
        text,
        next,
        condition,
        effects,
    })
}

fn parse_choice_effects(
    value: &JsonValue,
    node_id: &str,
    choice_index: usize,
    context: &str,
) -> Result<Vec<DialogueEffect>, DialogueError> {
    let Some(effects_value) = value.get("effects") else {
        return Ok(Vec::new());
    };
    let effects_array = effects_value
        .as_array()
        .ok_or_else(|| invalid_json(format!("field 'effects' in {context} must be an array")))?;
    if effects_array.len() > MAX_DIALOGUE_EFFECTS {
        return Err(DialogueError::TooManyEffects {
            context: format!("choice {choice_index} of node '{node_id}'"),
            count: effects_array.len(),
            limit: MAX_DIALOGUE_EFFECTS,
        });
    }
    let mut effects = Vec::with_capacity(effects_array.len());
    for item in effects_array {
        effects.push(parse_effect(item)?);
    }
    Ok(effects)
}

fn parse_node_effects(
    value: &JsonValue,
    node_id: &str,
    context: &str,
) -> Result<Vec<DialogueEffect>, DialogueError> {
    let Some(effects_value) = value.get("on_enter") else {
        return Ok(Vec::new());
    };
    let effects_array = effects_value
        .as_array()
        .ok_or_else(|| invalid_json(format!("field 'on_enter' in {context} must be an array")))?;
    if effects_array.len() > MAX_DIALOGUE_EFFECTS {
        return Err(DialogueError::TooManyEffects {
            context: format!("on_enter of node '{node_id}'"),
            count: effects_array.len(),
            limit: MAX_DIALOGUE_EFFECTS,
        });
    }
    let mut effects = Vec::with_capacity(effects_array.len());
    for item in effects_array {
        effects.push(parse_effect(item)?);
    }
    Ok(effects)
}

fn parse_condition(value: &JsonValue, depth: usize) -> Result<DialogueCondition, DialogueError> {
    if depth > MAX_DIALOGUE_CONDITION_DEPTH {
        return Err(DialogueError::ConditionTooDeep {
            depth,
            limit: MAX_DIALOGUE_CONDITION_DEPTH,
        });
    }
    if value.as_object().is_none() {
        return Err(invalid_json("condition must be an object"));
    }
    let kind_value = required_field(value, "type", "condition")?;
    let kind = kind_value
        .as_str()
        .ok_or_else(|| invalid_json("field 'type' in condition must be a string"))?;
    match kind {
        "flag" => parse_flag_condition(value),
        "not" => parse_not_condition(value, depth),
        "all" => parse_all_any_condition(value, depth, true),
        "any" => parse_all_any_condition(value, depth, false),
        "var_compare" => parse_var_compare_condition(value),
        "has_item" => parse_has_item_condition(value),
        other => Err(DialogueError::InvalidCondition(format!(
            "unknown condition type '{other}'"
        ))),
    }
}

fn parse_flag_condition(value: &JsonValue) -> Result<DialogueCondition, DialogueError> {
    check_object_keys(value, &["type", "name", "value"], "flag condition")?;
    let name = required_string(value, "name", "flag condition")?;
    let flag_value = match value.get("value") {
        None | Some(JsonValue::Null) => None,
        Some(JsonValue::Bool(flag)) => Some(*flag),
        Some(_) => {
            return Err(invalid_json(
                "field 'value' in flag condition must be a boolean or null",
            ));
        }
    };
    Ok(DialogueCondition::Flag {
        name,
        value: flag_value,
    })
}

fn parse_not_condition(
    value: &JsonValue,
    depth: usize,
) -> Result<DialogueCondition, DialogueError> {
    check_object_keys(value, &["type", "condition"], "not condition")?;
    let inner = required_field(value, "condition", "not condition")?;
    Ok(DialogueCondition::Not(Box::new(parse_condition(
        inner,
        depth + 1,
    )?)))
}

fn parse_all_any_condition(
    value: &JsonValue,
    depth: usize,
    is_all: bool,
) -> Result<DialogueCondition, DialogueError> {
    let context = if is_all {
        "all condition"
    } else {
        "any condition"
    };
    check_object_keys(value, &["type", "conditions"], context)?;
    let list_value = required_field(value, "conditions", context)?;
    let list = list_value
        .as_array()
        .ok_or_else(|| invalid_json(format!("field 'conditions' in {context} must be an array")))?;
    let mut conditions = Vec::with_capacity(list.len());
    for item in list {
        conditions.push(parse_condition(item, depth + 1)?);
    }
    if is_all {
        Ok(DialogueCondition::All(conditions))
    } else {
        Ok(DialogueCondition::Any(conditions))
    }
}

fn parse_var_compare_condition(value: &JsonValue) -> Result<DialogueCondition, DialogueError> {
    check_object_keys(
        value,
        &["type", "name", "op", "value"],
        "var_compare condition",
    )?;
    let name = required_string(value, "name", "var_compare condition")?;
    let op_text = required_string(value, "op", "var_compare condition")?;
    let op = CompareOp::parse(&op_text).ok_or_else(|| {
        DialogueError::InvalidCondition(format!("unknown comparison operator '{op_text}'"))
    })?;
    let raw_value = required_field(value, "value", "var_compare condition")?;
    if !matches!(raw_value, JsonValue::Number(_)) {
        return Err(invalid_json(
            "field 'value' in var_compare condition must be a number",
        ));
    }
    let value = json_i64_safe(raw_value).ok_or_else(|| {
        DialogueError::InvalidCondition(
            "var_compare value must be an integer within the exact JSON range".to_owned(),
        )
    })?;
    Ok(DialogueCondition::VarCompare { name, op, value })
}

fn parse_has_item_condition(value: &JsonValue) -> Result<DialogueCondition, DialogueError> {
    check_object_keys(value, &["type", "name", "count"], "has_item condition")?;
    let name = required_string(value, "name", "has_item condition")?;
    let count = match value.get("count") {
        None | Some(JsonValue::Null) => 1,
        Some(JsonValue::Number(_)) => {
            let raw = value
                .get("count")
                .ok_or_else(|| invalid_json("missing field 'count' in has_item condition"))?;
            json_u32_exact(raw).ok_or_else(|| {
                DialogueError::InvalidCondition(
                    "has_item count must be a positive 32-bit integer".to_owned(),
                )
            })?
        }
        Some(_) => {
            return Err(invalid_json(
                "field 'count' in has_item condition must be a number or null",
            ));
        }
    };
    Ok(DialogueCondition::HasItem { name, count })
}

fn parse_effect(value: &JsonValue) -> Result<DialogueEffect, DialogueError> {
    if value.as_object().is_none() {
        return Err(invalid_json("effect must be an object"));
    }
    let kind_value = required_field(value, "type", "effect")?;
    let kind = kind_value
        .as_str()
        .ok_or_else(|| invalid_json("field 'type' in effect must be a string"))?;
    match kind {
        "set_flag" => {
            check_object_keys(value, &["type", "name", "value"], "set_flag effect")?;
            let name = required_string(value, "name", "set_flag effect")?;
            let raw = required_field(value, "value", "set_flag effect")?;
            let flag = match raw {
                JsonValue::Bool(flag) => *flag,
                _ => {
                    return Err(invalid_json(
                        "field 'value' in set_flag effect must be a boolean",
                    ));
                }
            };
            Ok(DialogueEffect::SetFlag { name, value: flag })
        }
        "set_var" => {
            check_object_keys(value, &["type", "name", "value"], "set_var effect")?;
            let name = required_string(value, "name", "set_var effect")?;
            let raw = required_field(value, "value", "set_var effect")?;
            let value = parse_effect_i64(raw, "value", "set_var effect")?;
            Ok(DialogueEffect::SetVar { name, value })
        }
        "add_var" => {
            check_object_keys(value, &["type", "name", "delta"], "add_var effect")?;
            let name = required_string(value, "name", "add_var effect")?;
            let raw = required_field(value, "delta", "add_var effect")?;
            let delta = parse_effect_i64(raw, "delta", "add_var effect")?;
            Ok(DialogueEffect::AddVar { name, delta })
        }
        "give_item" | "take_item" => {
            check_object_keys(value, &["type", "name", "count"], "item effect")?;
            let name = required_string(value, "name", "item effect")?;
            let raw = required_field(value, "count", "item effect")?;
            let count = parse_effect_u32(raw, "count", "item effect")?;
            if kind == "give_item" {
                Ok(DialogueEffect::GiveItem { name, count })
            } else {
                Ok(DialogueEffect::TakeItem { name, count })
            }
        }
        "emit_event" => {
            check_object_keys(value, &["type", "name"], "emit_event effect")?;
            let name = required_string(value, "name", "emit_event effect")?;
            Ok(DialogueEffect::EmitEvent { name })
        }
        other => Err(DialogueError::InvalidEffect(format!(
            "unknown effect type '{other}'"
        ))),
    }
}

fn parse_effect_i64(value: &JsonValue, field: &str, context: &str) -> Result<i64, DialogueError> {
    if !matches!(value, JsonValue::Number(_)) {
        return Err(invalid_json(format!(
            "field '{field}' in {context} must be a number"
        )));
    }
    json_i64_safe(value).ok_or_else(|| {
        DialogueError::InvalidEffect(format!(
            "{context} field '{field}' must be an integer within the exact JSON range"
        ))
    })
}

fn parse_effect_u32(value: &JsonValue, field: &str, context: &str) -> Result<u32, DialogueError> {
    if !matches!(value, JsonValue::Number(_)) {
        return Err(invalid_json(format!(
            "field '{field}' in {context} must be a number"
        )));
    }
    json_u32_exact(value).ok_or_else(|| {
        DialogueError::InvalidEffect(format!(
            "{context} field '{field}' must be a 32-bit unsigned integer"
        ))
    })
}

// ---------------------------------------------------------------------------
// JSON serialization
// ---------------------------------------------------------------------------

fn graph_to_json_value(graph: &DialogueGraph) -> Result<JsonValue, DialogueError> {
    let mut document = JsonValue::object();
    document.insert(
        "version",
        JsonValue::number(f64::from(DIALOGUE_SCHEMA_VERSION))?,
    )?;
    let start = graph.start.as_deref().ok_or(DialogueError::MissingStart)?;
    document.insert("start", JsonValue::string(start))?;
    if let Some(title) = &graph.title {
        document.insert("title", JsonValue::string(title.clone()))?;
    }
    let mut nodes = Vec::with_capacity(graph.nodes.len());
    for node in &graph.nodes {
        nodes.push(node_to_json_value(node)?);
    }
    document.insert("nodes", JsonValue::Array(nodes))?;
    Ok(document)
}

fn node_to_json_value(node: &DialogueNode) -> Result<JsonValue, DialogueError> {
    let mut object = JsonValue::object();
    object.insert("id", JsonValue::string(node.id.clone()))?;
    object.insert("speaker", JsonValue::string(node.speaker.clone()))?;
    let portrait = node
        .portrait
        .as_ref()
        .map_or(JsonValue::Null, |value| JsonValue::string(value.clone()));
    object.insert("portrait", portrait)?;
    let lines = node.lines.iter().cloned().map(JsonValue::string).collect();
    object.insert("lines", JsonValue::Array(lines))?;
    let next = node
        .next
        .as_ref()
        .map_or(JsonValue::Null, |value| JsonValue::string(value.clone()));
    object.insert("next", next)?;
    let mut choices = Vec::with_capacity(node.choices.len());
    for choice in &node.choices {
        choices.push(choice_to_json_value(choice)?);
    }
    object.insert("choices", JsonValue::Array(choices))?;
    let mut on_enter = Vec::with_capacity(node.on_enter.len());
    for effect in &node.on_enter {
        on_enter.push(effect_to_json_value(effect)?);
    }
    object.insert("on_enter", JsonValue::Array(on_enter))?;
    Ok(object)
}

fn choice_to_json_value(choice: &DialogueChoice) -> Result<JsonValue, DialogueError> {
    let mut object = JsonValue::object();
    object.insert("text", JsonValue::string(choice.text.clone()))?;
    let next = choice
        .next
        .as_ref()
        .map_or(JsonValue::Null, |value| JsonValue::string(value.clone()));
    object.insert("next", next)?;
    let condition = match &choice.condition {
        Some(condition) => condition_to_json_value(condition)?,
        None => JsonValue::Null,
    };
    object.insert("condition", condition)?;
    let mut effects = Vec::with_capacity(choice.effects.len());
    for effect in &choice.effects {
        effects.push(effect_to_json_value(effect)?);
    }
    object.insert("effects", JsonValue::Array(effects))?;
    Ok(object)
}

fn condition_to_json_value(condition: &DialogueCondition) -> Result<JsonValue, DialogueError> {
    let mut object = JsonValue::object();
    match condition {
        DialogueCondition::Flag { name, value } => {
            object.insert("type", JsonValue::string("flag"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
            if let Some(value) = value {
                object.insert("value", JsonValue::Bool(*value))?;
            }
        }
        DialogueCondition::Not(inner) => {
            object.insert("type", JsonValue::string("not"))?;
            object.insert("condition", condition_to_json_value(inner)?)?;
        }
        DialogueCondition::All(conditions) => {
            object.insert("type", JsonValue::string("all"))?;
            let mut items = Vec::with_capacity(conditions.len());
            for item in conditions {
                items.push(condition_to_json_value(item)?);
            }
            object.insert("conditions", JsonValue::Array(items))?;
        }
        DialogueCondition::Any(conditions) => {
            object.insert("type", JsonValue::string("any"))?;
            let mut items = Vec::with_capacity(conditions.len());
            for item in conditions {
                items.push(condition_to_json_value(item)?);
            }
            object.insert("conditions", JsonValue::Array(items))?;
        }
        DialogueCondition::VarCompare { name, op, value } => {
            object.insert("type", JsonValue::string("var_compare"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
            object.insert("op", JsonValue::string(op.as_str()))?;
            object.insert("value", JsonValue::number(*value as f64)?)?;
        }
        DialogueCondition::HasItem { name, count } => {
            object.insert("type", JsonValue::string("has_item"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
            object.insert("count", JsonValue::number(f64::from(*count))?)?;
        }
    }
    Ok(object)
}

fn effect_to_json_value(effect: &DialogueEffect) -> Result<JsonValue, DialogueError> {
    let mut object = JsonValue::object();
    match effect {
        DialogueEffect::SetFlag { name, value } => {
            object.insert("type", JsonValue::string("set_flag"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
            object.insert("value", JsonValue::Bool(*value))?;
        }
        DialogueEffect::SetVar { name, value } => {
            object.insert("type", JsonValue::string("set_var"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
            object.insert("value", JsonValue::number(*value as f64)?)?;
        }
        DialogueEffect::AddVar { name, delta } => {
            object.insert("type", JsonValue::string("add_var"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
            object.insert("delta", JsonValue::number(*delta as f64)?)?;
        }
        DialogueEffect::GiveItem { name, count } => {
            object.insert("type", JsonValue::string("give_item"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
            object.insert("count", JsonValue::number(f64::from(*count))?)?;
        }
        DialogueEffect::TakeItem { name, count } => {
            object.insert("type", JsonValue::string("take_item"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
            object.insert("count", JsonValue::number(f64::from(*count))?)?;
        }
        DialogueEffect::EmitEvent { name } => {
            object.insert("type", JsonValue::string("emit_event"))?;
            object.insert("name", JsonValue::string(name.clone()))?;
        }
    }
    Ok(object)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as StdError;

    const SAMPLE_JSON: &str = r#"{
      "version": 1,
      "start": "gate",
      "title": "Gatekeeper",
      "nodes": [
        {
          "id": "gate",
          "speaker": "Guard",
          "portrait": "portraits/guard",
          "lines": ["Halt, traveler.", "State your business."],
          "next": null,
          "choices": [
            {
              "text": "I have the key.",
              "next": "quest",
              "condition": {"type": "has_item", "name": "rusty_key", "count": 1},
              "effects": [
                {"type": "set_flag", "name": "accepted_quest", "value": true},
                {"type": "set_var", "name": "gold", "value": 10},
                {"type": "add_var", "name": "gold", "delta": -3},
                {"type": "give_item", "name": "bread", "count": 1},
                {"type": "emit_event", "name": "quest.accepted"}
              ]
            },
            {
              "text": "Ask about the key.",
              "next": "gate",
              "condition": {
                "type": "all",
                "conditions": [
                  {"type": "flag", "name": "met_guard", "value": true},
                  {"type": "not", "condition": {"type": "flag", "name": "refused"}},
                  {
                    "type": "any",
                    "conditions": [
                      {"type": "has_item", "name": "rusty_key"},
                      {"type": "var_compare", "name": "trust", "op": "ge", "value": 2}
                    ]
                  }
                ]
              },
              "effects": [{"type": "add_var", "name": "trust", "delta": 1}]
            },
            {
              "text": "Leave.",
              "next": null,
              "condition": {"type": "flag", "name": "met_guard", "value": false},
              "effects": [
                {"type": "take_item", "name": "rusty_key", "count": 1},
                {"type": "emit_event", "name": "gate.left"}
              ]
            }
          ],
          "on_enter": [
            {"type": "set_flag", "name": "met_guard", "value": true},
            {"type": "emit_event", "name": "sfx.open"}
          ]
        },
        {
          "id": "quest",
          "speaker": "Guard",
          "portrait": null,
          "lines": ["Thank you.", "Go in peace."],
          "next": "gate",
          "choices": [],
          "on_enter": [
            {"type": "give_item", "name": "map", "count": 1},
            {"type": "emit_event", "name": "quest.started"}
          ]
        }
      ]
    }"#;

    fn graph_json(nodes_json: &str) -> String {
        format!(r#"{{"version":1,"start":"start","nodes":[{nodes_json}]}}"#)
    }

    fn parse_ok(json: &str) -> DialogueGraph {
        DialogueGraph::from_json(json).unwrap()
    }

    fn parse_err(json: &str) -> DialogueError {
        DialogueGraph::from_json(json).unwrap_err()
    }

    fn start_node_json(extra: &str) -> String {
        format!(r#"{{"id":"start","speaker":"S","lines":["Hello."]{extra}}}"#)
    }

    fn node_with_choices(choices_json: &str) -> String {
        graph_json(&format!(
            r#"{{"id":"start","speaker":"S","lines":["Hello."],"choices":[{choices_json}]}}"#
        ))
    }

    fn graph_with_condition(condition_json: &str) -> String {
        node_with_choices(&format!(
            r#"{{"text":"Go","next":null,"condition":{condition_json}}}"#
        ))
    }

    fn graph_with_effect(effect_json: &str) -> String {
        graph_json(&format!(
            r#"{{"id":"start","speaker":"S","lines":["Hello."],"on_enter":[{effect_json}]}}"#
        ))
    }

    fn choice_effect_graph(effect_json: &str) -> String {
        node_with_choices(&format!(
            r#"{{"text":"Go","next":null,"effects":[{effect_json}]}}"#
        ))
    }

    fn nested_not_json(depth: usize, leaf: &str) -> String {
        let mut result = leaf.to_owned();
        for _ in 1..depth {
            result = format!(r#"{{"type":"not","condition":{result}}}"#);
        }
        result
    }

    fn repeat_join(item: &str, count: usize) -> String {
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(item);
        }
        items.join(",")
    }

    #[test]
    fn sample_graph_round_trip_covers_all_schema_types() {
        let graph = parse_ok(SAMPLE_JSON);
        assert_eq!(graph.version, DIALOGUE_SCHEMA_VERSION);
        assert_eq!(graph.start.as_deref(), Some("gate"));
        assert_eq!(graph.title.as_deref(), Some("Gatekeeper"));
        assert_eq!(graph.nodes.len(), 2);
        let gate = &graph.nodes[0];
        assert_eq!(gate.id, "gate");
        assert_eq!(gate.speaker, "Guard");
        assert_eq!(gate.portrait.as_deref(), Some("portraits/guard"));
        assert_eq!(gate.lines.len(), 2);
        assert_eq!(gate.choices.len(), 3);
        assert_eq!(gate.on_enter.len(), 2);
        assert!(matches!(gate.on_enter[0], DialogueEffect::SetFlag { .. }));
        assert!(matches!(
            gate.choices[0].condition,
            Some(DialogueCondition::HasItem { count: 1, .. })
        ));
        assert!(matches!(
            gate.choices[0].effects[1],
            DialogueEffect::SetVar { value: 10, .. }
        ));
        assert!(matches!(
            gate.choices[0].effects[2],
            DialogueEffect::AddVar { delta: -3, .. }
        ));
        assert!(matches!(
            gate.choices[0].effects[3],
            DialogueEffect::GiveItem { count: 1, .. }
        ));
        assert!(matches!(
            gate.choices[0].effects[4],
            DialogueEffect::EmitEvent { .. }
        ));
        assert!(matches!(
            gate.choices[1].condition,
            Some(DialogueCondition::All(_))
        ));
        assert!(matches!(
            gate.choices[2].condition,
            Some(DialogueCondition::Flag {
                value: Some(false),
                ..
            })
        ));
        assert!(matches!(
            gate.choices[2].effects[0],
            DialogueEffect::TakeItem { count: 1, .. }
        ));
        let quest = &graph.nodes[1];
        assert_eq!(quest.portrait, None);
        assert_eq!(quest.next.as_deref(), Some("gate"));
        assert!(quest.choices.is_empty());
        assert_eq!(quest.on_enter.len(), 2);

        let first = graph.to_json().unwrap();
        let second = graph.to_json().unwrap();
        assert_eq!(first, second);
        assert!(first.starts_with(
            "{\n    \"version\": 1,\n    \"start\": \"gate\",\n    \"title\": \"Gatekeeper\",\n    \"nodes\": ["
        ));
        assert!(first.contains("\"portrait\": null"));
        assert!(first.contains("\"choices\": []"));
        let tags = [
            "\"type\": \"flag\"",
            "\"type\": \"not\"",
            "\"type\": \"all\"",
            "\"type\": \"any\"",
            "\"type\": \"has_item\"",
            "\"type\": \"var_compare\"",
            "\"type\": \"set_flag\"",
            "\"type\": \"set_var\"",
            "\"type\": \"add_var\"",
            "\"type\": \"give_item\"",
            "\"type\": \"take_item\"",
            "\"type\": \"emit_event\"",
        ];
        for tag in tags {
            assert!(first.contains(tag), "missing tag {tag}");
        }
        let reparsed = parse_ok(&first);
        assert_eq!(reparsed, graph);
        assert_eq!(reparsed.to_json().unwrap(), first);
    }

    #[test]
    fn omitted_optional_fields_default_and_serialize_canonically() {
        let graph = parse_ok(&graph_json(&start_node_json("")));
        assert_eq!(graph.title, None);
        let node = &graph.nodes[0];
        assert_eq!(node.portrait, None);
        assert_eq!(node.next, None);
        assert!(node.choices.is_empty());
        assert!(node.on_enter.is_empty());
        let json = graph.to_json().unwrap();
        assert!(!json.contains("\"title\""));
        assert!(json.contains("\"portrait\": null"));
        assert!(json.contains("\"next\": null"));
        assert!(json.contains("\"choices\": []"));
        assert!(json.contains("\"on_enter\": []"));
        assert_eq!(parse_ok(&json), graph);

        let explicit_null = graph_json(&start_node_json(
            r#","portrait":null,"next":null,"choices":[],"on_enter":[]"#,
        ));
        assert_eq!(parse_ok(&explicit_null), graph);
        let title_null = format!(
            r#"{{"version":1,"start":"start","title":null,"nodes":[{}]}}"#,
            start_node_json("")
        );
        assert_eq!(parse_ok(&title_null).title, None);
        let conditional =
            node_with_choices(r#"{"text":"Go","next":null,"condition":null,"effects":[]}"#);
        let parsed = parse_ok(&conditional);
        assert_eq!(parsed.nodes[0].choices[0].condition, None);
        let choice_json = parsed.to_json().unwrap();
        assert!(choice_json.contains("\"condition\": null"));
        assert!(choice_json.contains("\"effects\": []"));
        assert_eq!(parse_ok(&choice_json), parsed);
    }

    #[test]
    fn malformed_and_duplicate_json_map_to_json_error() {
        assert!(matches!(parse_err("{"), DialogueError::Json(_)));
        assert!(matches!(parse_err("not json"), DialogueError::Json(_)));
        assert_eq!(
            parse_err(r#"{"version":1,"version":1,"start":"start","nodes":[]}"#),
            DialogueError::Json(JsonError::DuplicateKey)
        );
        assert_eq!(
            parse_err(r#"{"version":1,"start":"start","nodes":[]} trailing"#),
            DialogueError::Json(JsonError::TrailingData)
        );
        assert!(matches!(
            parse_err(r#"{"version":1,"start":"start","nodes":[],}"#),
            DialogueError::Json(_)
        ));
        let error = parse_err("[]");
        assert!(matches!(error, DialogueError::InvalidJson(_)));
        assert!(error.source().is_none());
    }

    #[test]
    fn version_and_top_level_fields_are_strict() {
        assert_eq!(
            parse_err(r#"{"version":2,"start":"start","nodes":[]}"#),
            DialogueError::UnsupportedVersion(2)
        );
        assert_eq!(
            parse_err(r#"{"version":0,"start":"start","nodes":[]}"#),
            DialogueError::UnsupportedVersion(0)
        );
        let invalid = [
            r"[]",
            r#"{"start":"start","nodes":[]}"#,
            r#"{"version":"1","start":"start","nodes":[]}"#,
            r#"{"version":1.5,"start":"start","nodes":[]}"#,
            r#"{"version":-1,"start":"start","nodes":[]}"#,
            r#"{"version":4294967296,"start":"start","nodes":[]}"#,
            r#"{"version":1,"start":"start"}"#,
            r#"{"version":1,"start":"start","nodes":{}}"#,
            r#"{"version":1,"start":"start","nodes":null}"#,
            r#"{"version":1,"start":5,"nodes":[]}"#,
            r#"{"version":1,"start":"start","title":5,"nodes":[]}"#,
        ];
        for doc in invalid {
            assert!(
                matches!(parse_err(doc), DialogueError::InvalidJson(_)),
                "doc: {doc}"
            );
        }
        assert_eq!(
            parse_err(r#"{"version":1,"start":"start","nodes":[]}"#),
            DialogueError::EmptyNodes
        );
        let node = start_node_json("");
        let missing_start = [
            format!(r#"{{"version":1,"nodes":[{node}]}}"#),
            format!(r#"{{"version":1,"start":null,"nodes":[{node}]}}"#),
            format!(r#"{{"version":1,"start":"","nodes":[{node}]}}"#),
        ];
        for doc in missing_start {
            assert_eq!(parse_err(&doc), DialogueError::MissingStart, "doc: {doc}");
        }
        let unknown_start =
            graph_json(&start_node_json("")).replace("\"start\":\"start\"", "\"start\":\"ghost\"");
        assert_eq!(
            parse_err(&unknown_start),
            DialogueError::UnknownStart("ghost".to_owned())
        );
    }

    #[test]
    fn unknown_fields_are_rejected_with_context() {
        let cases = [
            (
                r#"{"version":1,"start":"start","nodes":[],"extra":1}"#.to_owned(),
                "dialogue graph",
                "extra",
            ),
            (
                graph_json(&start_node_json(r#","extra":true"#)),
                "node at index 0",
                "extra",
            ),
            (
                node_with_choices(r#"{"text":"Go","extra":1}"#),
                "choice 0 of node 'start'",
                "extra",
            ),
            (
                graph_with_condition(r#"{"type":"flag","name":"x","extra":1}"#),
                "flag condition",
                "extra",
            ),
            (
                graph_with_effect(r#"{"type":"emit_event","name":"e","extra":1}"#),
                "emit_event effect",
                "extra",
            ),
        ];
        for (doc, expected_context, expected_field) in cases {
            let DialogueError::UnknownField { context, field } = parse_err(&doc) else {
                panic!("expected UnknownField for {doc}");
            };
            assert_eq!(context, expected_context, "doc: {doc}");
            assert_eq!(field, expected_field, "doc: {doc}");
        }
    }

    #[test]
    fn node_and_choice_shape_errors_are_strict() {
        let cases = [
            graph_json(r#"{"speaker":"S","lines":["L"]}"#),
            graph_json(r#"{"id":"start","lines":["L"]}"#),
            graph_json(r#"{"id":"start","speaker":"S"}"#),
            graph_json(r#"{"id":1,"speaker":"S","lines":["L"]}"#),
            graph_json(r#"{"id":"start","speaker":[],"lines":["L"]}"#),
            graph_json(r#"{"id":"start","speaker":"S","lines":"L"}"#),
            graph_json(r#"{"id":"start","speaker":"S","lines":[1]}"#),
            graph_json(r#"{"id":"start","speaker":"S","lines":[null]}"#),
            graph_json(&start_node_json(r#","portrait":7"#)),
            graph_json(&start_node_json(r#","next":false"#)),
            graph_json(&start_node_json(r#","choices":null"#)),
            graph_json(&start_node_json(r#","choices":{}"#)),
            graph_json(&start_node_json(r#","on_enter":null"#)),
            graph_json(&start_node_json(r#","on_enter":"x""#)),
            node_with_choices(r#"{"next":null}"#),
            node_with_choices(r#"{"text":9,"next":null}"#),
            node_with_choices(r#"{"text":"Go","next":3}"#),
            node_with_choices(r#""go""#),
            node_with_choices(r#"{"text":"Go","condition":7}"#),
            node_with_choices(r#"{"text":"Go","condition":"x"}"#),
            node_with_choices(r#"{"text":"Go","condition":[]}"#),
            node_with_choices(r#"{"text":"Go","effects":null}"#),
            node_with_choices(r#"{"text":"Go","effects":{}}"#),
            node_with_choices(r#"{"text":"Go","effects":["e"]}"#),
        ];
        for doc in cases {
            assert!(
                matches!(parse_err(&doc), DialogueError::InvalidJson(_)),
                "doc: {doc}"
            );
        }
    }

    #[test]
    fn node_and_line_limits_are_enforced_in_json() {
        let chain = |count: usize| -> Vec<String> {
            (0..count)
                .map(|index| {
                    let id = format!("n{index}");
                    let next = if index + 1 < count {
                        format!("\"n{}\"", index + 1)
                    } else {
                        "null".to_owned()
                    };
                    format!(r#"{{"id":"{id}","speaker":"S","lines":["L"],"next":{next}}}"#)
                })
                .collect()
        };
        let nodes = chain(MAX_DIALOGUE_NODES + 1);
        let doc = format!(
            r#"{{"version":1,"start":"n0","nodes":[{}]}}"#,
            nodes.join(",")
        );
        assert_eq!(
            parse_err(&doc),
            DialogueError::TooManyNodes {
                count: MAX_DIALOGUE_NODES + 1,
                limit: MAX_DIALOGUE_NODES,
            }
        );
        let boundary = format!(
            r#"{{"version":1,"start":"n0","nodes":[{}]}}"#,
            chain(MAX_DIALOGUE_NODES).join(",")
        );
        assert_eq!(parse_ok(&boundary).nodes.len(), MAX_DIALOGUE_NODES);

        let line = r#""line""#;
        let too_many = format!(
            r#"{{"version":1,"start":"start","nodes":[{{"id":"start","speaker":"S","lines":[{}]}}]}}"#,
            repeat_join(line, MAX_DIALOGUE_LINES + 1)
        );
        assert_eq!(
            parse_err(&too_many),
            DialogueError::TooManyLines {
                node: "start".to_owned(),
                count: MAX_DIALOGUE_LINES + 1,
                limit: MAX_DIALOGUE_LINES,
            }
        );
        let ok_lines = format!(
            r#"{{"version":1,"start":"start","nodes":[{{"id":"start","speaker":"S","lines":[{}]}}]}}"#,
            repeat_join(line, MAX_DIALOGUE_LINES)
        );
        assert_eq!(parse_ok(&ok_lines).nodes[0].lines.len(), MAX_DIALOGUE_LINES);
    }

    #[test]
    fn choice_and_effect_limits_are_enforced_in_json() {
        let choice = r#"{"text":"Go","next":null}"#;
        let too_many_choices = node_with_choices(&repeat_join(choice, MAX_DIALOGUE_CHOICES + 1));
        assert_eq!(
            parse_err(&too_many_choices),
            DialogueError::TooManyChoices {
                node: "start".to_owned(),
                count: MAX_DIALOGUE_CHOICES + 1,
                limit: MAX_DIALOGUE_CHOICES,
            }
        );
        let ok_choices = node_with_choices(&repeat_join(choice, MAX_DIALOGUE_CHOICES));
        assert_eq!(
            parse_ok(&ok_choices).nodes[0].choices.len(),
            MAX_DIALOGUE_CHOICES
        );

        let effect = r#"{"type":"emit_event","name":"e"}"#;
        let effects_json = repeat_join(effect, MAX_DIALOGUE_EFFECTS + 1);
        let too_many_on_enter = graph_json(&format!(
            r#"{{"id":"start","speaker":"S","lines":["L"],"on_enter":[{effects_json}]}}"#
        ));
        assert_eq!(
            parse_err(&too_many_on_enter),
            DialogueError::TooManyEffects {
                context: "on_enter of node 'start'".to_owned(),
                count: MAX_DIALOGUE_EFFECTS + 1,
                limit: MAX_DIALOGUE_EFFECTS,
            }
        );
        let too_many_choice_effects = node_with_choices(&format!(
            r#"{{"text":"Go","next":null,"effects":[{effects_json}]}}"#
        ));
        assert_eq!(
            parse_err(&too_many_choice_effects),
            DialogueError::TooManyEffects {
                context: "choice 0 of node 'start'".to_owned(),
                count: MAX_DIALOGUE_EFFECTS + 1,
                limit: MAX_DIALOGUE_EFFECTS,
            }
        );
        let ok_effects = repeat_join(effect, MAX_DIALOGUE_EFFECTS);
        let ok_doc = graph_json(&format!(
            r#"{{"id":"start","speaker":"S","lines":["L"],"on_enter":[{ok_effects}]}}"#
        ));
        assert_eq!(
            parse_ok(&ok_doc).nodes[0].on_enter.len(),
            MAX_DIALOGUE_EFFECTS
        );
        let ok_choice_doc = node_with_choices(&format!(
            r#"{{"text":"Go","next":null,"effects":[{ok_effects}]}}"#
        ));
        assert_eq!(
            parse_ok(&ok_choice_doc).nodes[0].choices[0].effects.len(),
            MAX_DIALOGUE_EFFECTS
        );
    }

    #[test]
    fn condition_depth_limit_is_enforced_during_parse() {
        let leaf = r#"{"type":"flag","name":"x"}"#;
        let depth_ok = graph_with_condition(&nested_not_json(MAX_DIALOGUE_CONDITION_DEPTH, leaf));
        let graph = parse_ok(&depth_ok);
        assert!(matches!(
            graph.nodes[0].choices[0].condition,
            Some(DialogueCondition::Not(_))
        ));
        let depth_too_deep =
            graph_with_condition(&nested_not_json(MAX_DIALOGUE_CONDITION_DEPTH + 1, leaf));
        assert_eq!(
            parse_err(&depth_too_deep),
            DialogueError::ConditionTooDeep {
                depth: MAX_DIALOGUE_CONDITION_DEPTH + 1,
                limit: MAX_DIALOGUE_CONDITION_DEPTH,
            }
        );
    }

    fn make_node(id: &str) -> DialogueNode {
        DialogueNode {
            id: id.to_owned(),
            speaker: "Speaker".to_owned(),
            portrait: None,
            lines: vec!["Line".to_owned()],
            next: None,
            choices: Vec::new(),
            on_enter: Vec::new(),
        }
    }

    fn make_choice(text: &str) -> DialogueChoice {
        DialogueChoice {
            text: text.to_owned(),
            next: None,
            condition: None,
            effects: Vec::new(),
        }
    }

    fn base_graph() -> DialogueGraph {
        DialogueGraph {
            version: DIALOGUE_SCHEMA_VERSION,
            start: Some("start".to_owned()),
            title: None,
            nodes: vec![make_node("start")],
        }
    }

    fn assert_validate_err(graph: &DialogueGraph, expected: DialogueError) {
        assert_eq!(graph.validate().unwrap_err(), expected);
    }

    fn nested_not_condition(depth: usize) -> DialogueCondition {
        let mut condition = DialogueCondition::Flag {
            name: "x".to_owned(),
            value: None,
        };
        for _ in 1..depth {
            condition = DialogueCondition::Not(Box::new(condition));
        }
        condition
    }

    #[test]
    fn validate_graph_structure_errors_are_typed() {
        let valid = base_graph();
        assert_eq!(valid.validate(), Ok(()));

        let mut wrong_version = base_graph();
        wrong_version.version = 2;
        assert_validate_err(&wrong_version, DialogueError::UnsupportedVersion(2));

        let mut empty = base_graph();
        empty.nodes.clear();
        assert_validate_err(&empty, DialogueError::EmptyNodes);

        let mut too_many = base_graph();
        too_many.nodes = (0..=MAX_DIALOGUE_NODES)
            .map(|index| make_node(&format!("n{index}")))
            .collect();
        assert_validate_err(
            &too_many,
            DialogueError::TooManyNodes {
                count: MAX_DIALOGUE_NODES + 1,
                limit: MAX_DIALOGUE_NODES,
            },
        );

        let mut duplicate = base_graph();
        duplicate.nodes.push(make_node("start"));
        assert_validate_err(&duplicate, DialogueError::DuplicateNode("start".to_owned()));

        let mut missing = base_graph();
        missing.start = None;
        assert_validate_err(&missing, DialogueError::MissingStart);
        missing.start = Some(String::new());
        assert_validate_err(&missing, DialogueError::MissingStart);
        missing.start = Some("ghost".to_owned());
        assert_validate_err(&missing, DialogueError::UnknownStart("ghost".to_owned()));

        let mut bad_next = base_graph();
        bad_next.nodes[0].next = Some("ghost".to_owned());
        assert_validate_err(
            &bad_next,
            DialogueError::UnknownNext {
                node: "start".to_owned(),
                next: "ghost".to_owned(),
            },
        );

        let mut bad_choice_next = base_graph();
        bad_choice_next.nodes[0].choices.push(DialogueChoice {
            next: Some("ghost".to_owned()),
            ..make_choice("Go")
        });
        assert_validate_err(
            &bad_choice_next,
            DialogueError::UnknownNext {
                node: "start".to_owned(),
                next: "ghost".to_owned(),
            },
        );

        let mut conflict = base_graph();
        conflict.nodes.push(make_node("target"));
        conflict.nodes[0].next = Some("target".to_owned());
        conflict.nodes[0].choices.push(make_choice("Stay"));
        assert_validate_err(
            &conflict,
            DialogueError::TransitionConflict {
                node: "start".to_owned(),
            },
        );
    }

    #[test]
    fn validate_name_rules_and_boundaries() {
        for bad in [
            String::new(),
            "a".repeat(MAX_DIALOGUE_NAME_CHARS + 1),
            "bad\nid".to_owned(),
            "bad\u{7}".to_owned(),
        ] {
            let mut graph = base_graph();
            graph.nodes[0].id = bad.clone();
            assert_validate_err(&graph, DialogueError::InvalidNodeId(bad));
        }
        let mut long_valid = base_graph();
        long_valid.nodes[0].id = "a".repeat(MAX_DIALOGUE_NAME_CHARS);
        long_valid.start = Some(long_valid.nodes[0].id.clone());
        assert_eq!(long_valid.validate(), Ok(()));

        for bad in [
            String::new(),
            "a".repeat(MAX_DIALOGUE_NAME_CHARS + 1),
            "bad\tname".to_owned(),
            "bad\u{1}".to_owned(),
        ] {
            let mut graph = base_graph();
            graph.nodes[0].speaker = bad.clone();
            assert_validate_err(&graph, DialogueError::InvalidSpeaker(bad));
        }
        let mut speaker_valid = base_graph();
        speaker_valid.nodes[0].speaker = "S".repeat(MAX_DIALOGUE_NAME_CHARS);
        assert_eq!(speaker_valid.validate(), Ok(()));

        for bad in [
            String::new(),
            "p".repeat(MAX_DIALOGUE_NAME_CHARS + 1),
            "bad\nportrait".to_owned(),
        ] {
            let mut graph = base_graph();
            graph.nodes[0].portrait = Some(bad.clone());
            assert_validate_err(&graph, DialogueError::InvalidName(bad));
        }
        let mut portrait_valid = base_graph();
        portrait_valid.nodes[0].portrait = Some("p".repeat(MAX_DIALOGUE_NAME_CHARS));
        assert_eq!(portrait_valid.validate(), Ok(()));
    }

    #[test]
    fn validate_text_rules_and_boundaries() {
        let valid_long = "a".repeat(MAX_DIALOGUE_TEXT_CHARS);
        let too_long = "a".repeat(MAX_DIALOGUE_TEXT_CHARS + 1);
        for bad in [
            String::new(),
            too_long.clone(),
            "bad\tline".to_owned(),
            "bad\u{0}line".to_owned(),
            "bad\rline".to_owned(),
        ] {
            let mut graph = base_graph();
            graph.nodes[0].lines = vec![bad];
            assert!(matches!(
                graph.validate(),
                Err(DialogueError::InvalidText(_))
            ));
        }
        let mut allowed = base_graph();
        allowed.nodes[0].lines = vec![valid_long.clone(), "two\nlines".to_owned()];
        assert_eq!(allowed.validate(), Ok(()));
        let mut multibyte_boundary = base_graph();
        multibyte_boundary.nodes[0].lines = vec!["é".repeat(MAX_DIALOGUE_TEXT_CHARS)];
        assert_eq!(multibyte_boundary.validate(), Ok(()));
        multibyte_boundary.nodes[0].lines = vec!["é".repeat(MAX_DIALOGUE_TEXT_CHARS + 1)];
        assert!(matches!(
            multibyte_boundary.validate(),
            Err(DialogueError::InvalidText(_))
        ));

        for bad in [String::new(), too_long.clone(), "bad\tchoice".to_owned()] {
            let mut graph = base_graph();
            graph.nodes[0].choices.push(DialogueChoice {
                text: bad,
                ..make_choice("unused")
            });
            assert!(matches!(
                graph.validate(),
                Err(DialogueError::InvalidText(_))
            ));
        }
        let mut title = base_graph();
        title.title = Some(String::new());
        assert!(matches!(
            title.validate(),
            Err(DialogueError::InvalidText(_))
        ));
        title.title = Some(too_long);
        assert!(matches!(
            title.validate(),
            Err(DialogueError::InvalidText(_))
        ));
        title.title = Some("bad\u{2}title".to_owned());
        assert!(matches!(
            title.validate(),
            Err(DialogueError::InvalidText(_))
        ));
        title.title = Some(valid_long);
        assert_eq!(title.validate(), Ok(()));
    }

    #[test]
    fn validate_condition_errors_programmatically() {
        let mut flag_name = base_graph();
        flag_name.nodes[0].choices.push(DialogueChoice {
            condition: Some(DialogueCondition::Flag {
                name: String::new(),
                value: None,
            }),
            ..make_choice("Go")
        });
        assert_validate_err(&flag_name, DialogueError::InvalidName(String::new()));

        for condition in [
            DialogueCondition::VarCompare {
                name: "bad\tname".to_owned(),
                op: CompareOp::Eq,
                value: 0,
            },
            DialogueCondition::HasItem {
                name: String::new(),
                count: 1,
            },
        ] {
            let mut graph = base_graph();
            graph.nodes[0].choices.push(DialogueChoice {
                condition: Some(condition),
                ..make_choice("Go")
            });
            assert!(matches!(
                graph.validate(),
                Err(DialogueError::InvalidName(_))
            ));
        }

        for value in [MAX_SAFE_JSON_INTEGER + 1, -MAX_SAFE_JSON_INTEGER - 1] {
            let mut graph = base_graph();
            graph.nodes[0].choices.push(DialogueChoice {
                condition: Some(DialogueCondition::VarCompare {
                    name: "v".to_owned(),
                    op: CompareOp::Eq,
                    value,
                }),
                ..make_choice("Go")
            });
            assert!(matches!(
                graph.validate(),
                Err(DialogueError::InvalidCondition(_))
            ));
        }
        let mut zero_items = base_graph();
        zero_items.nodes[0].choices.push(DialogueChoice {
            condition: Some(DialogueCondition::All(vec![
                DialogueCondition::Flag {
                    name: "ok".to_owned(),
                    value: None,
                },
                DialogueCondition::HasItem {
                    name: "key".to_owned(),
                    count: 0,
                },
            ])),
            ..make_choice("Go")
        });
        assert!(matches!(
            zero_items.validate(),
            Err(DialogueError::InvalidCondition(_))
        ));

        let mut boundary = base_graph();
        boundary.nodes[0].choices.push(DialogueChoice {
            condition: Some(DialogueCondition::Any(vec![
                DialogueCondition::VarCompare {
                    name: "v".to_owned(),
                    op: CompareOp::Le,
                    value: MAX_SAFE_JSON_INTEGER,
                },
                DialogueCondition::VarCompare {
                    name: "v".to_owned(),
                    op: CompareOp::Ge,
                    value: -MAX_SAFE_JSON_INTEGER,
                },
                DialogueCondition::HasItem {
                    name: "key".to_owned(),
                    count: u32::MAX,
                },
            ])),
            ..make_choice("Go")
        });
        assert_eq!(boundary.validate(), Ok(()));
    }

    #[test]
    fn validate_deep_condition_stops_at_limit() {
        let mut ok = base_graph();
        ok.nodes[0].choices.push(DialogueChoice {
            condition: Some(nested_not_condition(MAX_DIALOGUE_CONDITION_DEPTH)),
            ..make_choice("Go")
        });
        assert_eq!(ok.validate(), Ok(()));

        let mut too_deep = base_graph();
        too_deep.nodes[0].choices.push(DialogueChoice {
            condition: Some(nested_not_condition(MAX_DIALOGUE_CONDITION_DEPTH + 1)),
            ..make_choice("Go")
        });
        assert_validate_err(
            &too_deep,
            DialogueError::ConditionTooDeep {
                depth: MAX_DIALOGUE_CONDITION_DEPTH + 1,
                limit: MAX_DIALOGUE_CONDITION_DEPTH,
            },
        );

        let mut very_deep = base_graph();
        very_deep.nodes[0].choices.push(DialogueChoice {
            condition: Some(nested_not_condition(200)),
            ..make_choice("Go")
        });
        assert_eq!(
            very_deep.validate().unwrap_err(),
            DialogueError::ConditionTooDeep {
                depth: MAX_DIALOGUE_CONDITION_DEPTH + 1,
                limit: MAX_DIALOGUE_CONDITION_DEPTH,
            }
        );
        assert_eq!(
            nested_not_condition(200)
                .evaluate(&DialogueState::new())
                .unwrap_err(),
            DialogueError::ConditionTooDeep {
                depth: MAX_DIALOGUE_CONDITION_DEPTH + 1,
                limit: MAX_DIALOGUE_CONDITION_DEPTH,
            }
        );
    }

    #[test]
    fn validate_effect_errors_programmatically() {
        for effect in [
            DialogueEffect::GiveItem {
                name: "i".to_owned(),
                count: 0,
            },
            DialogueEffect::TakeItem {
                name: "i".to_owned(),
                count: 0,
            },
            DialogueEffect::SetVar {
                name: "v".to_owned(),
                value: MAX_SAFE_JSON_INTEGER + 1,
            },
            DialogueEffect::AddVar {
                name: "v".to_owned(),
                delta: -MAX_SAFE_JSON_INTEGER - 1,
            },
        ] {
            let mut graph = base_graph();
            graph.nodes[0].on_enter.push(effect);
            assert!(matches!(
                graph.validate(),
                Err(DialogueError::InvalidEffect(_))
            ));
            assert!(matches!(
                graph.to_json(),
                Err(DialogueError::InvalidEffect(_))
            ));
        }
        for effect in [
            DialogueEffect::EmitEvent {
                name: String::new(),
            },
            DialogueEffect::EmitEvent {
                name: "bad\nevent".to_owned(),
            },
            DialogueEffect::GiveItem {
                name: "bad\titem".to_owned(),
                count: 1,
            },
            DialogueEffect::SetFlag {
                name: "a".repeat(MAX_DIALOGUE_NAME_CHARS + 1),
                value: true,
            },
        ] {
            let mut graph = base_graph();
            graph.nodes[0].on_enter.push(effect);
            assert!(matches!(
                graph.validate(),
                Err(DialogueError::InvalidName(_))
            ));
        }
    }

    #[test]
    fn validate_effect_limits_and_boundaries_programmatically() {
        let mut too_many_on_enter = base_graph();
        too_many_on_enter.nodes[0].on_enter = vec![
            DialogueEffect::EmitEvent {
                name: "e".to_owned(),
            };
            MAX_DIALOGUE_EFFECTS + 1
        ];
        assert_eq!(
            too_many_on_enter.validate().unwrap_err(),
            DialogueError::TooManyEffects {
                context: "on_enter of node 'start'".to_owned(),
                count: MAX_DIALOGUE_EFFECTS + 1,
                limit: MAX_DIALOGUE_EFFECTS,
            }
        );
        let mut too_many_choice = base_graph();
        too_many_choice.nodes[0].choices.push(DialogueChoice {
            effects: vec![
                DialogueEffect::EmitEvent {
                    name: "e".to_owned(),
                };
                MAX_DIALOGUE_EFFECTS + 1
            ],
            ..make_choice("Go")
        });
        assert_eq!(
            too_many_choice.validate().unwrap_err(),
            DialogueError::TooManyEffects {
                context: "choice 0 of node 'start'".to_owned(),
                count: MAX_DIALOGUE_EFFECTS + 1,
                limit: MAX_DIALOGUE_EFFECTS,
            }
        );

        let mut boundary = base_graph();
        boundary.nodes[0].on_enter = vec![
            DialogueEffect::SetVar {
                name: "v".to_owned(),
                value: MAX_SAFE_JSON_INTEGER,
            },
            DialogueEffect::AddVar {
                name: "v".to_owned(),
                delta: -MAX_SAFE_JSON_INTEGER,
            },
            DialogueEffect::GiveItem {
                name: "i".to_owned(),
                count: u32::MAX,
            },
        ];
        assert_eq!(boundary.validate(), Ok(()));
        let json = boundary.to_json().unwrap();
        assert_eq!(parse_ok(&json), boundary);
        assert!(json.contains("9007199254740991"));
        assert!(json.contains("-9007199254740991"));
        assert!(json.contains("4294967295"));
    }

    #[test]
    fn json_condition_forms_parse_and_round_trip() {
        let ops = ["eq", "not_eq", "lt", "le", "gt", "ge"];
        for (index, op) in ops.iter().enumerate() {
            let value = index as i64 - 2;
            let doc = graph_with_condition(&format!(
                r#"{{"type":"var_compare","name":"v","op":"{op}","value":{value}}}"#
            ));
            let graph = parse_ok(&doc);
            let expected_op = CompareOp::parse(op).unwrap();
            assert_eq!(expected_op.as_str(), *op);
            assert_eq!(
                graph.nodes[0].choices[0].condition,
                Some(DialogueCondition::VarCompare {
                    name: "v".to_owned(),
                    op: expected_op,
                    value,
                })
            );
            assert_eq!(parse_ok(&graph.to_json().unwrap()), graph);
        }
        let cases = [
            (
                r#"{"type":"flag","name":"a"}"#,
                DialogueCondition::Flag {
                    name: "a".to_owned(),
                    value: None,
                },
            ),
            (
                r#"{"type":"flag","name":"a","value":null}"#,
                DialogueCondition::Flag {
                    name: "a".to_owned(),
                    value: None,
                },
            ),
            (
                r#"{"type":"flag","name":"a","value":true}"#,
                DialogueCondition::Flag {
                    name: "a".to_owned(),
                    value: Some(true),
                },
            ),
            (
                r#"{"type":"flag","name":"a","value":false}"#,
                DialogueCondition::Flag {
                    name: "a".to_owned(),
                    value: Some(false),
                },
            ),
            (
                r#"{"type":"has_item","name":"key"}"#,
                DialogueCondition::HasItem {
                    name: "key".to_owned(),
                    count: 1,
                },
            ),
            (
                r#"{"type":"has_item","name":"key","count":null}"#,
                DialogueCondition::HasItem {
                    name: "key".to_owned(),
                    count: 1,
                },
            ),
            (
                r#"{"type":"has_item","name":"key","count":3}"#,
                DialogueCondition::HasItem {
                    name: "key".to_owned(),
                    count: 3,
                },
            ),
            (
                r#"{"type":"has_item","name":"key","count":4294967295}"#,
                DialogueCondition::HasItem {
                    name: "key".to_owned(),
                    count: u32::MAX,
                },
            ),
        ];
        for (json, expected) in cases {
            let graph = parse_ok(&graph_with_condition(json));
            assert_eq!(graph.nodes[0].choices[0].condition, Some(expected));
            assert_eq!(parse_ok(&graph.to_json().unwrap()), graph);
        }
    }

    #[test]
    fn json_condition_parse_errors_are_typed() {
        let invalid_json = [
            r"5",
            r#"{"type":5,"name":"a"}"#,
            r#"{"name":"a"}"#,
            r#"{"type":"flag","name":"a","value":1}"#,
            r#"{"type":"flag","name":"a","value":"true"}"#,
            r#"{"type":"not"}"#,
            r#"{"type":"not","condition":5}"#,
            r#"{"type":"all"}"#,
            r#"{"type":"all","conditions":{}}"#,
            r#"{"type":"all","conditions":[5]}"#,
            r#"{"type":"any","conditions":"x"}"#,
            r#"{"type":"var_compare","name":"v","op":"ge"}"#,
            r#"{"type":"var_compare","name":"v","op":5,"value":1}"#,
            r#"{"type":"var_compare","name":"v","op":"ge","value":"1"}"#,
            r#"{"type":"var_compare","name":"v","op":"ge","value":null}"#,
            r#"{"type":"has_item","name":"k","count":"1"}"#,
            r#"{"type":"has_item","name":"k","count":false}"#,
            r#"{"type":"has_item"}"#,
        ];
        for condition in invalid_json {
            let doc = graph_with_condition(condition);
            assert!(
                matches!(parse_err(&doc), DialogueError::InvalidJson(_)),
                "condition: {condition}"
            );
        }
        let invalid_condition = [
            r#"{"type":"mystery"}"#,
            r#"{"type":"var_compare","name":"v","op":"ne","value":1}"#,
            r#"{"type":"var_compare","name":"v","op":"ge","value":1.5}"#,
            r#"{"type":"var_compare","name":"v","op":"ge","value":9007199254740992}"#,
            r#"{"type":"var_compare","name":"v","op":"ge","value":-9007199254740992}"#,
            r#"{"type":"has_item","name":"k","count":0}"#,
            r#"{"type":"has_item","name":"k","count":-1}"#,
            r#"{"type":"has_item","name":"k","count":1.5}"#,
            r#"{"type":"has_item","name":"k","count":4294967296}"#,
        ];
        for condition in invalid_condition {
            let doc = graph_with_condition(condition);
            assert!(
                matches!(parse_err(&doc), DialogueError::InvalidCondition(_)),
                "condition: {condition}"
            );
        }
        let boundary = graph_with_condition(&format!(
            r#"{{"type":"var_compare","name":"v","op":"eq","value":{MAX_SAFE_JSON_INTEGER}}}"#
        ));
        assert_eq!(parse_ok(&boundary).validate(), Ok(()));
        let boundary_min = graph_with_condition(&format!(
            r#"{{"type":"var_compare","name":"v","op":"eq","value":-{MAX_SAFE_JSON_INTEGER}}}"#
        ));
        assert_eq!(parse_ok(&boundary_min).validate(), Ok(()));
    }

    #[test]
    fn json_condition_invalid_names_are_rejected() {
        for condition in [
            r#"{"type":"flag","name":""}"#,
            r#"{"type":"flag","name":"bad\tname"}"#,
            r#"{"type":"var_compare","name":"bad\nname","op":"eq","value":0}"#,
            r#"{"type":"has_item","name":"bad\u0000name"}"#,
        ] {
            let doc = graph_with_condition(condition);
            assert!(
                matches!(parse_err(&doc), DialogueError::InvalidName(_)),
                "condition: {condition}"
            );
        }
    }

    #[test]
    fn json_effect_forms_parse_and_round_trip() {
        let cases = [
            (
                r#"{"type":"set_flag","name":"f","value":true}"#,
                DialogueEffect::SetFlag {
                    name: "f".to_owned(),
                    value: true,
                },
            ),
            (
                r#"{"type":"set_flag","name":"f","value":false}"#,
                DialogueEffect::SetFlag {
                    name: "f".to_owned(),
                    value: false,
                },
            ),
            (
                r#"{"type":"set_var","name":"v","value":-7}"#,
                DialogueEffect::SetVar {
                    name: "v".to_owned(),
                    value: -7,
                },
            ),
            (
                r#"{"type":"set_var","name":"v","value":9007199254740991}"#,
                DialogueEffect::SetVar {
                    name: "v".to_owned(),
                    value: MAX_SAFE_JSON_INTEGER,
                },
            ),
            (
                r#"{"type":"add_var","name":"v","delta":5}"#,
                DialogueEffect::AddVar {
                    name: "v".to_owned(),
                    delta: 5,
                },
            ),
            (
                r#"{"type":"add_var","name":"v","delta":-9007199254740991}"#,
                DialogueEffect::AddVar {
                    name: "v".to_owned(),
                    delta: -MAX_SAFE_JSON_INTEGER,
                },
            ),
            (
                r#"{"type":"give_item","name":"i","count":1}"#,
                DialogueEffect::GiveItem {
                    name: "i".to_owned(),
                    count: 1,
                },
            ),
            (
                r#"{"type":"give_item","name":"i","count":4294967295}"#,
                DialogueEffect::GiveItem {
                    name: "i".to_owned(),
                    count: u32::MAX,
                },
            ),
            (
                r#"{"type":"take_item","name":"i","count":2}"#,
                DialogueEffect::TakeItem {
                    name: "i".to_owned(),
                    count: 2,
                },
            ),
            (
                r#"{"type":"emit_event","name":"e.name"}"#,
                DialogueEffect::EmitEvent {
                    name: "e.name".to_owned(),
                },
            ),
        ];
        for (json, expected) in cases {
            let graph = parse_ok(&graph_with_effect(json));
            assert_eq!(graph.nodes[0].on_enter, vec![expected]);
            assert_eq!(parse_ok(&graph.to_json().unwrap()), graph);
        }
        let choice_graph = parse_ok(&choice_effect_graph(r#"{"type":"emit_event","name":"e"}"#));
        assert_eq!(
            choice_graph.nodes[0].choices[0].effects,
            vec![DialogueEffect::EmitEvent {
                name: "e".to_owned(),
            }]
        );
        assert_eq!(parse_ok(&choice_graph.to_json().unwrap()), choice_graph);
    }

    #[test]
    fn json_effect_parse_errors_are_typed() {
        let invalid_json = [
            r"7",
            r#"{"type":5,"name":"f","value":true}"#,
            r#"{"name":"f","value":true}"#,
            r#"{"type":"set_flag","name":"f","value":1}"#,
            r#"{"type":"set_flag","name":"f","value":null}"#,
            r#"{"type":"set_flag","value":true}"#,
            r#"{"type":"set_var","name":"v"}"#,
            r#"{"type":"set_var","name":"v","value":"1"}"#,
            r#"{"type":"add_var","name":"v"}"#,
            r#"{"type":"add_var","name":"v","delta":true}"#,
            r#"{"type":"give_item","name":"i","count":"1"}"#,
            r#"{"type":"give_item","name":"i","count":null}"#,
            r#"{"type":"take_item","count":1}"#,
            r#"{"type":"emit_event"}"#,
            r#"{"type":"emit_event","name":5}"#,
        ];
        for effect in invalid_json {
            let doc = graph_with_effect(effect);
            assert!(
                matches!(parse_err(&doc), DialogueError::InvalidJson(_)),
                "effect: {effect}"
            );
        }
        let invalid_effect = [
            r#"{"type":"mystery"}"#,
            r#"{"type":"set_var","name":"v","value":1.5}"#,
            r#"{"type":"set_var","name":"v","value":9007199254740992}"#,
            r#"{"type":"add_var","name":"v","delta":-9007199254740992}"#,
            r#"{"type":"give_item","name":"i","count":0}"#,
            r#"{"type":"take_item","name":"i","count":0}"#,
            r#"{"type":"give_item","name":"i","count":-1}"#,
            r#"{"type":"take_item","name":"i","count":1.5}"#,
            r#"{"type":"give_item","name":"i","count":4294967296}"#,
        ];
        for effect in invalid_effect {
            let doc = graph_with_effect(effect);
            assert!(
                matches!(parse_err(&doc), DialogueError::InvalidEffect(_)),
                "effect: {effect}"
            );
        }
        for effect in [
            r#"{"type":"set_flag","name":"","value":true}"#,
            r#"{"type":"emit_event","name":"bad\nname"}"#,
            r#"{"type":"give_item","name":"a\tb","count":1}"#,
        ] {
            let doc = graph_with_effect(effect);
            assert!(
                matches!(parse_err(&doc), DialogueError::InvalidName(_)),
                "effect: {effect}"
            );
        }
        let choice_doc = choice_effect_graph(r#"{"type":"take_item","name":"i","count":0}"#);
        assert!(matches!(
            parse_err(&choice_doc),
            DialogueError::InvalidEffect(_)
        ));
    }

    fn eval(condition: &DialogueCondition, state: &DialogueState) -> bool {
        condition.evaluate(state).unwrap()
    }

    #[test]
    fn flag_conditions_and_invalid_condition_errors() {
        let mut state = DialogueState::new();
        let required = DialogueCondition::Flag {
            name: "seen".to_owned(),
            value: None,
        };
        let expected_false = DialogueCondition::Flag {
            name: "seen".to_owned(),
            value: Some(false),
        };
        let expected_true = DialogueCondition::Flag {
            name: "seen".to_owned(),
            value: Some(true),
        };
        assert!(!eval(&required, &state));
        assert!(!eval(&expected_true, &state));
        assert!(eval(&expected_false, &state));
        state.set_flag("seen", true).unwrap();
        assert!(eval(&required, &state));
        assert!(eval(&expected_true, &state));
        assert!(!eval(&expected_false, &state));
        state.set_flag("seen", false).unwrap();
        assert!(!eval(&required, &state));
        assert!(!eval(&expected_true, &state));
        assert!(eval(&expected_false, &state));

        for condition in [
            DialogueCondition::Flag {
                name: String::new(),
                value: None,
            },
            DialogueCondition::VarCompare {
                name: "bad\tname".to_owned(),
                op: CompareOp::Eq,
                value: 0,
            },
            DialogueCondition::HasItem {
                name: "bad\nitem".to_owned(),
                count: 1,
            },
        ] {
            assert!(matches!(
                condition.evaluate(&state),
                Err(DialogueError::InvalidName(_))
            ));
        }
        let unsafe_compare = DialogueCondition::VarCompare {
            name: "v".to_owned(),
            op: CompareOp::Eq,
            value: MAX_SAFE_JSON_INTEGER + 1,
        };
        assert!(matches!(
            unsafe_compare.evaluate(&state),
            Err(DialogueError::InvalidCondition(_))
        ));
        let zero_items = DialogueCondition::HasItem {
            name: "key".to_owned(),
            count: 0,
        };
        assert!(matches!(
            zero_items.evaluate(&state),
            Err(DialogueError::InvalidCondition(_))
        ));
    }

    #[test]
    fn logical_conditions_nest_and_validate_all_branches() {
        let mut state = DialogueState::new();
        state.set_flag("a", true).unwrap();
        let a = DialogueCondition::Flag {
            name: "a".to_owned(),
            value: None,
        };
        let b = DialogueCondition::Flag {
            name: "b".to_owned(),
            value: None,
        };
        assert!(eval(&DialogueCondition::All(Vec::new()), &state));
        assert!(!eval(&DialogueCondition::Any(Vec::new()), &state));
        assert!(!eval(
            &DialogueCondition::Not(Box::new(DialogueCondition::All(Vec::new()))),
            &state
        ));
        assert!(eval(
            &DialogueCondition::Not(Box::new(DialogueCondition::Any(Vec::new()))),
            &state
        ));
        assert!(eval(
            &DialogueCondition::All(vec![a.clone(), DialogueCondition::Not(Box::new(b.clone()))]),
            &state
        ));
        assert!(!eval(
            &DialogueCondition::All(vec![a.clone(), b.clone()]),
            &state
        ));
        assert!(eval(
            &DialogueCondition::Any(vec![b.clone(), a.clone()]),
            &state
        ));
        assert!(!eval(&DialogueCondition::Any(vec![b.clone()]), &state));
        assert!(!eval(&DialogueCondition::Not(Box::new(a.clone())), &state));
        let nested = DialogueCondition::All(vec![
            DialogueCondition::Any(vec![b.clone(), a.clone()]),
            DialogueCondition::Not(Box::new(DialogueCondition::All(vec![b.clone(), b.clone()]))),
        ]);
        assert!(eval(&nested, &state));

        let hidden_invalid = DialogueCondition::HasItem {
            name: "key".to_owned(),
            count: 0,
        };
        let any_invalid = DialogueCondition::Any(vec![a.clone(), hidden_invalid.clone()]);
        assert!(matches!(
            any_invalid.evaluate(&state),
            Err(DialogueError::InvalidCondition(_))
        ));
        let all_invalid = DialogueCondition::All(vec![b.clone(), hidden_invalid]);
        assert!(matches!(
            all_invalid.evaluate(&state),
            Err(DialogueError::InvalidCondition(_))
        ));
        let deep_invalid = DialogueCondition::Any(vec![
            a.clone(),
            nested_not_condition(MAX_DIALOGUE_CONDITION_DEPTH + 1),
        ]);
        assert_eq!(
            deep_invalid.evaluate(&state).unwrap_err(),
            DialogueError::ConditionTooDeep {
                depth: MAX_DIALOGUE_CONDITION_DEPTH + 1,
                limit: MAX_DIALOGUE_CONDITION_DEPTH,
            }
        );
        assert!(!eval(&DialogueCondition::Not(Box::new(a)), &state));
    }

    #[test]
    fn var_compare_all_operators_and_absent_default() {
        let mut state = DialogueState::new();
        state.set_var("v", 5).unwrap();
        let table = [
            (CompareOp::Eq, [false, true, false]),
            (CompareOp::NotEq, [true, false, true]),
            (CompareOp::Lt, [false, false, true]),
            (CompareOp::Le, [false, true, true]),
            (CompareOp::Gt, [true, false, false]),
            (CompareOp::Ge, [true, true, false]),
        ];
        for (op, expected) in table {
            for (offset, value) in [4, 5, 6].into_iter().enumerate() {
                let condition = DialogueCondition::VarCompare {
                    name: "v".to_owned(),
                    op,
                    value,
                };
                assert_eq!(
                    eval(&condition, &state),
                    expected[offset],
                    "op {:?} with rhs {value}",
                    op.as_str()
                );
            }
        }
        let absent = DialogueState::new();
        assert!(eval(
            &DialogueCondition::VarCompare {
                name: "missing".to_owned(),
                op: CompareOp::Eq,
                value: 0,
            },
            &absent
        ));
        assert!(eval(
            &DialogueCondition::VarCompare {
                name: "missing".to_owned(),
                op: CompareOp::Lt,
                value: 1,
            },
            &absent
        ));
        assert!(eval(
            &DialogueCondition::VarCompare {
                name: "missing".to_owned(),
                op: CompareOp::Ge,
                value: -1,
            },
            &absent
        ));
        state.set_var("negative", -10).unwrap();
        assert!(eval(
            &DialogueCondition::VarCompare {
                name: "negative".to_owned(),
                op: CompareOp::Le,
                value: -10,
            },
            &state
        ));
    }

    #[test]
    fn has_item_conditions_compare_thresholds() {
        let mut state = DialogueState::new();
        let condition = |count| DialogueCondition::HasItem {
            name: "key".to_owned(),
            count,
        };
        assert!(!eval(&condition(1), &state));
        state.give_item("key", 0).unwrap();
        assert!(!eval(&condition(1), &state));
        state.give_item("key", 2).unwrap();
        assert!(eval(&condition(1), &state));
        assert!(eval(&condition(2), &state));
        assert!(!eval(&condition(3), &state));
        state.give_item("key", u32::MAX - 2).unwrap();
        assert!(eval(&condition(u32::MAX), &state));
        assert!(matches!(
            condition(0).evaluate(&state),
            Err(DialogueError::InvalidCondition(_))
        ));
        assert!(matches!(
            DialogueCondition::HasItem {
                name: String::new(),
                count: 1,
            }
            .evaluate(&state),
            Err(DialogueError::InvalidName(_))
        ));
    }

    #[test]
    fn nested_collectives_count_towards_condition_depth() {
        let state = DialogueState::new();
        let too_deep =
            DialogueCondition::All(vec![nested_not_condition(MAX_DIALOGUE_CONDITION_DEPTH)]);
        assert_eq!(
            too_deep.evaluate(&state).unwrap_err(),
            DialogueError::ConditionTooDeep {
                depth: MAX_DIALOGUE_CONDITION_DEPTH + 1,
                limit: MAX_DIALOGUE_CONDITION_DEPTH,
            }
        );
        let exact = DialogueCondition::Not(Box::new(nested_not_condition(
            MAX_DIALOGUE_CONDITION_DEPTH - 1,
        )));
        assert!(eval(&exact, &state));
        let any_wrapped = DialogueCondition::Any(vec![DialogueCondition::Not(Box::new(
            nested_not_condition(MAX_DIALOGUE_CONDITION_DEPTH - 2),
        ))]);
        assert_eq!(any_wrapped.evaluate(&state), Ok(false));
    }

    #[test]
    fn state_defaults_accessors_and_overwrites() {
        let mut state = DialogueState::default();
        assert_eq!(state, DialogueState::new());
        assert!(state.flags().is_empty());
        assert!(state.vars().is_empty());
        assert!(state.items().is_empty());
        assert!(!state.flag("missing"));
        assert_eq!(state.var("missing"), 0);
        assert_eq!(state.item_count("missing"), 0);

        state.set_flag("b", true).unwrap();
        state.set_flag("a", false).unwrap();
        state.set_flag("b", false).unwrap();
        assert_eq!(state.flags().len(), 2);
        let flag_keys: Vec<&str> = state.flags().keys().map(String::as_str).collect();
        assert_eq!(flag_keys, vec!["a", "b"]);
        assert!(!state.flag("a"));
        assert!(!state.flag("b"));

        state.set_var("z", -5).unwrap();
        state.set_var("a", -MAX_SAFE_JSON_INTEGER).unwrap();
        state.set_var("z", MAX_SAFE_JSON_INTEGER).unwrap();
        let var_keys: Vec<&str> = state.vars().keys().map(String::as_str).collect();
        assert_eq!(var_keys, vec!["a", "z"]);
        assert_eq!(state.var("a"), -MAX_SAFE_JSON_INTEGER);
        assert_eq!(state.var("z"), MAX_SAFE_JSON_INTEGER);

        state.give_item("b", 2).unwrap();
        state.give_item("a", 1).unwrap();
        state.give_item("b", 3).unwrap();
        let item_keys: Vec<&str> = state.items().keys().map(String::as_str).collect();
        assert_eq!(item_keys, vec!["a", "b"]);
        assert_eq!(state.item_count("b"), 5);

        let clone = state.clone();
        assert_eq!(clone, state);
        assert!(format!("{state:?}").contains("DialogueState"));
        let mut changed = state.clone();
        changed.set_flag("a", true).unwrap();
        assert_ne!(changed, state);
        assert!(!state.flag("a"));
    }

    #[test]
    fn state_add_var_handles_defaults_and_overflows() {
        let mut state = DialogueState::new();
        state.add_var("v", 5).unwrap();
        assert_eq!(state.var("v"), 5);
        state.add_var("v", -2).unwrap();
        assert_eq!(state.var("v"), 3);
        state.add_var("zero", 0).unwrap();
        assert_eq!(state.var("zero"), 0);
        assert!(state.vars().contains_key("zero"));
        state.add_var("negative", -3).unwrap();
        assert_eq!(state.var("negative"), -3);

        state.set_var("max", MAX_SAFE_JSON_INTEGER).unwrap();
        assert_eq!(
            state.add_var("max", 1),
            Err(DialogueError::IntegerOutOfSafeRange {
                context: "max".to_owned(),
                value: MAX_SAFE_JSON_INTEGER + 1,
            })
        );
        assert_eq!(state.var("max"), MAX_SAFE_JSON_INTEGER);
        state.set_var("min", -MAX_SAFE_JSON_INTEGER).unwrap();
        assert_eq!(
            state.add_var("min", -1),
            Err(DialogueError::IntegerOutOfSafeRange {
                context: "min".to_owned(),
                value: -MAX_SAFE_JSON_INTEGER - 1,
            })
        );
        assert_eq!(state.var("min"), -MAX_SAFE_JSON_INTEGER);
        state.add_var("max", 0).unwrap();
        assert_eq!(state.var("max"), MAX_SAFE_JSON_INTEGER);
        state
            .set_var("near_max", MAX_SAFE_JSON_INTEGER - 2)
            .unwrap();
        state.add_var("near_max", 2).unwrap();
        assert_eq!(state.var("near_max"), MAX_SAFE_JSON_INTEGER);

        // Raw i64 overflow is still rejected even if operands are within safe range.
        let mut overflow = DialogueState::new();
        overflow.set_var("raw", MAX_SAFE_JSON_INTEGER).unwrap();
        assert_eq!(
            overflow.add_var("raw", i64::MAX),
            Err(DialogueError::ArithmeticOverflow("raw".to_owned()))
        );
        assert_eq!(overflow.var("raw"), MAX_SAFE_JSON_INTEGER);

        let before = state.clone();
        assert_eq!(
            state.add_var("", 1),
            Err(DialogueError::InvalidName(String::new()))
        );
        assert_eq!(
            state.add_var("bad\tname", 1),
            Err(DialogueError::InvalidName("bad\tname".to_owned()))
        );
        assert_eq!(state, before);
    }

    #[test]
    fn state_var_rejects_values_outside_safe_json_integer_range() {
        let mut state = DialogueState::new();
        let limit = MAX_SAFE_JSON_INTEGER;
        state.set_var("ok_max", limit).unwrap();
        state.set_var("ok_min", -limit).unwrap();
        assert_eq!(state.var("ok_max"), limit);
        assert_eq!(state.var("ok_min"), -limit);

        let before = state.clone();
        assert_eq!(
            state.set_var("bad", limit + 1),
            Err(DialogueError::IntegerOutOfSafeRange {
                context: "bad".to_owned(),
                value: limit + 1,
            })
        );
        assert_eq!(
            state.set_var("bad", -limit - 1),
            Err(DialogueError::IntegerOutOfSafeRange {
                context: "bad".to_owned(),
                value: -limit - 1,
            })
        );
        assert_eq!(state, before);

        state.set_var("edge", limit - 1).unwrap();
        let before = state.clone();
        assert_eq!(
            state.add_var("edge", 2),
            Err(DialogueError::IntegerOutOfSafeRange {
                context: "edge".to_owned(),
                value: limit + 1,
            })
        );
        assert_eq!(state, before);
    }

    #[test]
    fn state_item_operations_validate_and_rollback() {
        let mut state = DialogueState::new();
        state.give_item("zero", 0).unwrap();
        state.take_item("zero", 0).unwrap();
        assert!(state.items().is_empty());
        assert!(matches!(
            state.give_item("", 0),
            Err(DialogueError::InvalidName(_))
        ));
        assert!(matches!(
            state.take_item("bad\nitem", 0),
            Err(DialogueError::InvalidName(_))
        ));
        assert!(state.items().is_empty());

        state.give_item("key", 3).unwrap();
        state.take_item("key", 1).unwrap();
        assert_eq!(state.item_count("key"), 2);
        let before = state.clone();
        assert_eq!(
            state.take_item("key", 3),
            Err(DialogueError::InsufficientItems {
                name: "key".to_owned(),
                available: 2,
                required: 3,
            })
        );
        assert_eq!(state, before);
        assert_eq!(
            state.take_item("absent", 1),
            Err(DialogueError::InsufficientItems {
                name: "absent".to_owned(),
                available: 0,
                required: 1,
            })
        );
        assert_eq!(state, before);
        state.take_item("key", 2).unwrap();
        assert!(state.items().is_empty());
        assert!(!state.items().contains_key("key"));

        state.give_item("full", u32::MAX).unwrap();
        let before = state.clone();
        assert_eq!(
            state.give_item("full", 1),
            Err(DialogueError::ArithmeticOverflow("full".to_owned()))
        );
        assert_eq!(state, before);
        state.take_item("full", 1).unwrap();
        assert_eq!(state.item_count("full"), u32::MAX - 1);
        state.give_item("full", 1).unwrap();
        assert_eq!(state.item_count("full"), u32::MAX);
    }

    #[test]
    fn state_limits_enforce_new_keys_only() {
        let mut flags = DialogueState::new();
        for index in 0..MAX_DIALOGUE_FLAGS {
            flags
                .set_flag(&format!("f{index:04}"), index % 2 == 0)
                .unwrap();
        }
        assert_eq!(
            flags.set_flag("f_new", true),
            Err(DialogueError::TooManyFlags {
                count: MAX_DIALOGUE_FLAGS + 1,
                limit: MAX_DIALOGUE_FLAGS,
            })
        );
        assert_eq!(flags.flags().len(), MAX_DIALOGUE_FLAGS);
        flags.set_flag("f0000", false).unwrap();
        assert!(!flags.flag("f0000"));
        assert_eq!(flags.flags().len(), MAX_DIALOGUE_FLAGS);

        let mut vars = DialogueState::new();
        for index in 0..MAX_DIALOGUE_VARIABLES {
            vars.set_var(&format!("v{index:04}"), index as i64).unwrap();
        }
        assert_eq!(
            vars.set_var("v_new", 1),
            Err(DialogueError::TooManyVariables {
                count: MAX_DIALOGUE_VARIABLES + 1,
                limit: MAX_DIALOGUE_VARIABLES,
            })
        );
        assert_eq!(
            vars.add_var("v_new", 2),
            Err(DialogueError::TooManyVariables {
                count: MAX_DIALOGUE_VARIABLES + 1,
                limit: MAX_DIALOGUE_VARIABLES,
            })
        );
        assert_eq!(vars.vars().len(), MAX_DIALOGUE_VARIABLES);
        vars.set_var("v0000", 7).unwrap();
        vars.add_var("v0000", 1).unwrap();
        assert_eq!(vars.var("v0000"), 8);

        let mut items = DialogueState::new();
        for index in 0..MAX_DIALOGUE_ITEMS {
            items.give_item(&format!("i{index:04}"), 1).unwrap();
        }
        assert_eq!(
            items.give_item("i_new", 1),
            Err(DialogueError::TooManyItems {
                count: MAX_DIALOGUE_ITEMS + 1,
                limit: MAX_DIALOGUE_ITEMS,
            })
        );
        assert_eq!(items.items().len(), MAX_DIALOGUE_ITEMS);
        items.give_item("i_new", 0).unwrap();
        items.take_item("i_new", 0).unwrap();
        assert_eq!(items.items().len(), MAX_DIALOGUE_ITEMS);
        items.give_item("i0000", 2).unwrap();
        items.take_item("i0001", 1).unwrap();
        items.give_item("i_new", 1).unwrap();
        assert_eq!(items.item_count("i0000"), 3);
        assert_eq!(items.item_count("i_new"), 1);
        assert_eq!(items.item_count("i0001"), 0);
        assert_eq!(items.items().len(), MAX_DIALOGUE_ITEMS);
    }

    fn event(name: &str) -> DialogueEvent {
        DialogueEvent {
            name: name.to_owned(),
        }
    }

    fn emit(name: &str) -> DialogueEffect {
        DialogueEffect::EmitEvent {
            name: name.to_owned(),
        }
    }

    fn event_list(names: &[&str]) -> Vec<DialogueEvent> {
        names.iter().map(|name| event(name)).collect()
    }

    fn session_new(
        graph: DialogueGraph,
        state: DialogueState,
    ) -> (DialogueSession, Vec<DialogueEvent>) {
        DialogueSession::new(graph, state).unwrap()
    }

    fn linear_graph() -> DialogueGraph {
        let mut start = make_node("start");
        start.lines = vec!["one".to_owned(), "two".to_owned()];
        start.next = Some("middle".to_owned());
        start.on_enter = vec![
            DialogueEffect::SetVar {
                name: "steps".to_owned(),
                value: 1,
            },
            emit("start.enter"),
        ];
        let mut middle = make_node("middle");
        middle.lines = vec!["three".to_owned()];
        middle.next = Some("end".to_owned());
        middle.on_enter = vec![
            DialogueEffect::AddVar {
                name: "steps".to_owned(),
                delta: 1,
            },
            emit("middle.enter"),
        ];
        let mut end = make_node("end");
        end.lines = vec!["four".to_owned()];
        end.on_enter = vec![
            DialogueEffect::AddVar {
                name: "steps".to_owned(),
                delta: 1,
            },
            emit("end.enter"),
        ];
        let mut graph = base_graph();
        graph.nodes = vec![start, middle, end];
        graph
    }

    fn choice_graph() -> DialogueGraph {
        let mut start = make_node("start");
        start.lines = vec!["Question one".to_owned(), "Question two".to_owned()];
        start.choices = vec![
            DialogueChoice {
                text: "Buy".to_owned(),
                next: Some("shop".to_owned()),
                condition: Some(DialogueCondition::VarCompare {
                    name: "gold".to_owned(),
                    op: CompareOp::Ge,
                    value: 10,
                }),
                effects: vec![
                    DialogueEffect::SetFlag {
                        name: "bought".to_owned(),
                        value: true,
                    },
                    DialogueEffect::AddVar {
                        name: "gold".to_owned(),
                        delta: -5,
                    },
                    emit("choice.buy"),
                ],
            },
            DialogueChoice {
                text: "Coupon".to_owned(),
                next: None,
                condition: Some(DialogueCondition::Flag {
                    name: "coupon".to_owned(),
                    value: Some(true),
                }),
                effects: vec![emit("choice.coupon")],
            },
            DialogueChoice {
                text: "Secret".to_owned(),
                next: None,
                condition: Some(DialogueCondition::Flag {
                    name: "secret".to_owned(),
                    value: None,
                }),
                effects: vec![emit("choice.secret")],
            },
            DialogueChoice {
                text: "Cancel".to_owned(),
                ..make_choice("unused")
            },
        ];
        let mut shop = make_node("shop");
        shop.speaker = "Merchant".to_owned();
        shop.portrait = Some("portraits/merchant".to_owned());
        shop.lines = vec!["Here you go.".to_owned()];
        shop.choices = vec![
            DialogueChoice {
                text: "Great".to_owned(),
                condition: Some(DialogueCondition::Flag {
                    name: "bought".to_owned(),
                    value: Some(true),
                }),
                ..make_choice("unused")
            },
            DialogueChoice {
                text: "Hmm".to_owned(),
                condition: Some(DialogueCondition::Flag {
                    name: "missing".to_owned(),
                    value: None,
                }),
                ..make_choice("unused")
            },
        ];
        shop.on_enter = vec![
            DialogueEffect::AddVar {
                name: "gold".to_owned(),
                delta: 1,
            },
            DialogueEffect::GiveItem {
                name: "map".to_owned(),
                count: 1,
            },
            emit("shop.enter"),
        ];
        let mut graph = base_graph();
        graph.nodes = vec![start, shop];
        graph
    }

    fn choice_initial_state() -> DialogueState {
        let mut state = DialogueState::new();
        state.set_var("gold", 10).unwrap();
        state.set_flag("coupon", true).unwrap();
        state
    }

    #[test]
    fn session_new_enters_start_applies_effects_and_caches_view() {
        let mut graph = base_graph();
        graph.nodes[0] = DialogueNode {
            id: "start".to_owned(),
            speaker: "Guide".to_owned(),
            portrait: Some("portraits/guide".to_owned()),
            lines: vec!["First page".to_owned(), "Second page".to_owned()],
            next: None,
            choices: Vec::new(),
            on_enter: vec![
                DialogueEffect::SetFlag {
                    name: "seen".to_owned(),
                    value: true,
                },
                DialogueEffect::SetVar {
                    name: "visits".to_owned(),
                    value: 1,
                },
                DialogueEffect::GiveItem {
                    name: "key".to_owned(),
                    count: 2,
                },
                emit("enter.start"),
            ],
        };
        let mut initial = DialogueState::new();
        initial.set_flag("carry", true).unwrap();
        let initial_snapshot = initial.clone();
        let (session, start_events) = session_new(graph.clone(), initial);
        assert_eq!(start_events, event_list(&["enter.start"]));
        assert!(initial_snapshot.flag("carry"));
        assert!(!initial_snapshot.flag("seen"));
        assert_eq!(session.graph(), &graph);
        assert!(session.state().flag("carry"));
        assert!(session.state().flag("seen"));
        assert_eq!(session.state().var("visits"), 1);
        assert_eq!(session.state().item_count("key"), 2);
        let view = session.view().unwrap();
        assert_eq!(view.node_id, "start");
        assert_eq!(view.speaker, "Guide");
        assert_eq!(view.portrait.as_deref(), Some("portraits/guide"));
        assert_eq!(view.page_index, 0);
        assert_eq!(view.page_count, 2);
        assert_eq!(view.text, "First page");
        assert!(view.choices.is_empty());
        assert!(!view.is_last_page);
        assert_eq!(session.node_id(), Some("start"));
        assert!(!session.is_ended());
        assert!(!session.is_awaiting_choice());
        let first_read = session.view().unwrap();
        let second_read = session.view().unwrap();
        assert!(std::ptr::eq(first_read, second_read));
        assert_eq!(session.state().var("visits"), 1);
    }

    #[test]
    fn session_linear_pages_transition_and_end() {
        let (mut session, start_events) = session_new(linear_graph(), DialogueState::new());
        assert_eq!(start_events, event_list(&["start.enter"]));
        assert_eq!(session.view().unwrap().text, "one");
        assert_eq!(session.view().unwrap().page_index, 0);
        assert_eq!(session.state().var("steps"), 1);

        let step = session.advance_page().unwrap();
        assert!(step.events.is_empty());
        assert_eq!(step.outcome, DialogueOutcome::Continue);
        let view = session.view().unwrap();
        assert_eq!(view.text, "two");
        assert_eq!(view.page_index, 1);
        assert!(view.is_last_page);
        assert_eq!(session.state().var("steps"), 1);

        let step = session.advance_page().unwrap();
        assert_eq!(step.events, event_list(&["middle.enter"]));
        assert_eq!(step.outcome, DialogueOutcome::Continue);
        assert_eq!(session.node_id(), Some("middle"));
        assert_eq!(session.state().var("steps"), 2);
        assert_eq!(session.view().unwrap().text, "three");
        assert!(session.view().unwrap().is_last_page);

        let step = session.advance_page().unwrap();
        assert_eq!(step.events, event_list(&["end.enter"]));
        assert_eq!(step.outcome, DialogueOutcome::Continue);
        assert_eq!(session.node_id(), Some("end"));
        assert_eq!(session.state().var("steps"), 3);
        assert_eq!(session.view().unwrap().text, "four");
        let view_snapshot = session.view().unwrap().clone();

        let step = session.advance_page().unwrap();
        assert!(step.events.is_empty());
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("end".to_owned()),
            }
        );
        assert!(session.is_ended());
        assert_eq!(session.node_id(), None);
        assert_eq!(session.view(), None);
        assert!(!session.is_awaiting_choice());
        assert_eq!(session.state().var("steps"), 3);
        assert_eq!(view_snapshot.text, "four");

        let before = session.state().clone();
        assert_eq!(session.advance_page(), Err(DialogueError::DialogueEnded));
        assert_eq!(session.select_choice(0), Err(DialogueError::DialogueEnded));
        assert_eq!(session.state(), &before);
    }

    #[test]
    fn session_single_page_linear_end_and_linear_errors() {
        let mut graph = base_graph();
        graph.nodes[0].on_enter = vec![emit("open")];
        let (mut session, open_events) = session_new(graph, DialogueState::new());
        assert_eq!(open_events, event_list(&["open"]));
        assert_eq!(session.view().unwrap().page_count, 1);
        assert!(session.view().unwrap().is_last_page);
        assert!(!session.is_awaiting_choice());
        let before = session.state().clone();
        assert_eq!(
            session.select_choice(0),
            Err(DialogueError::InvalidChoiceIndex { index: 0, count: 0 })
        );
        assert_eq!(session.state(), &before);
        let step = session.advance_page().unwrap();
        assert!(step.events.is_empty());
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("start".to_owned()),
            }
        );
        assert!(session.is_ended());
        assert_eq!(session.advance_page(), Err(DialogueError::DialogueEnded));
    }

    #[test]
    fn session_pages_and_choices_expose_availability() {
        let (mut session, start_events) = session_new(choice_graph(), choice_initial_state());
        assert!(start_events.is_empty());
        let view = session.view().unwrap();
        assert_eq!(view.node_id, "start");
        assert_eq!(view.page_index, 0);
        assert_eq!(view.page_count, 2);
        assert!(!view.is_last_page);
        assert_eq!(view.choices.len(), 4);
        let expected_texts = ["Buy", "Coupon", "Secret", "Cancel"];
        let expected_available = [true, true, false, true];
        for (index, choice) in view.choices.iter().enumerate() {
            assert_eq!(choice.index, index);
            assert_eq!(choice.text, expected_texts[index]);
            assert_eq!(choice.available, expected_available[index]);
        }
        assert!(!session.is_awaiting_choice());
        let initial_state = session.state().clone();
        let initial_view = view.clone();
        let initial_ptr = session.view().unwrap() as *const DialogueView;

        assert_eq!(
            session.select_choice(0),
            Err(DialogueError::NotLastPage {
                page_index: 0,
                page_count: 2,
            })
        );
        assert_eq!(session.state(), &initial_state);
        assert_eq!(session.view(), Some(&initial_view));
        assert_eq!(session.view().unwrap() as *const DialogueView, initial_ptr);

        let step = session.advance_page().unwrap();
        assert!(step.events.is_empty());
        assert_eq!(step.outcome, DialogueOutcome::WaitingForChoice);
        let view = session.view().unwrap();
        assert_eq!(view.page_index, 1);
        assert!(view.is_last_page);
        assert!(session.is_awaiting_choice());
        assert_eq!(view.text, "Question two");
        assert_eq!(view.choices.len(), 4);
        for (index, choice) in view.choices.iter().enumerate() {
            assert_eq!(choice.available, expected_available[index]);
        }
        let last_view = view.clone();
        let last_ptr = session.view().unwrap() as *const DialogueView;

        let step = session.advance_page().unwrap();
        assert!(step.events.is_empty());
        assert_eq!(step.outcome, DialogueOutcome::WaitingForChoice);
        assert_eq!(session.view(), Some(&last_view));
        assert_eq!(session.view().unwrap() as *const DialogueView, last_ptr);
        assert_eq!(session.state(), &initial_state);

        for (index, expected) in [
            (
                4usize,
                DialogueError::InvalidChoiceIndex { index: 4, count: 4 },
            ),
            (
                usize::MAX,
                DialogueError::InvalidChoiceIndex {
                    index: usize::MAX,
                    count: 4,
                },
            ),
            (2, DialogueError::ChoiceUnavailable { index: 2 }),
        ] {
            assert_eq!(session.select_choice(index), Err(expected));
            assert_eq!(session.state(), &initial_state);
            assert_eq!(session.view(), Some(&last_view));
            assert_eq!(session.view().unwrap() as *const DialogueView, last_ptr);
        }

        let step = session.select_choice(3).unwrap();
        assert!(step.events.is_empty());
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("start".to_owned()),
            }
        );
        assert!(session.is_ended());
        assert_eq!(session.state(), &initial_state);
    }

    #[test]
    fn session_choice_effects_transition_and_target_view() {
        let (mut session, _) = session_new(choice_graph(), choice_initial_state());
        let step = session.advance_page().unwrap();
        assert_eq!(step.outcome, DialogueOutcome::WaitingForChoice);
        let before = session.state().clone();
        let step = session.select_choice(0).unwrap();
        assert_eq!(step.events, event_list(&["choice.buy", "shop.enter"]));
        assert_eq!(step.outcome, DialogueOutcome::WaitingForChoice);
        assert_eq!(session.node_id(), Some("shop"));
        assert_eq!(session.state().var("gold"), 6);
        assert!(session.state().flag("bought"));
        assert!(session.state().flag("coupon"));
        assert_eq!(session.state().item_count("map"), 1);
        assert_eq!(before.var("gold"), 10);
        let view = session.view().unwrap();
        assert_eq!(view.node_id, "shop");
        assert_eq!(view.speaker, "Merchant");
        assert_eq!(view.portrait.as_deref(), Some("portraits/merchant"));
        assert_eq!(view.page_index, 0);
        assert_eq!(view.page_count, 1);
        assert!(view.is_last_page);
        assert_eq!(view.text, "Here you go.");
        assert_eq!(view.choices.len(), 2);
        assert_eq!(view.choices[0].index, 0);
        assert_eq!(view.choices[0].text, "Great");
        assert!(view.choices[0].available);
        assert_eq!(view.choices[1].index, 1);
        assert_eq!(view.choices[1].text, "Hmm");
        assert!(!view.choices[1].available);
        assert!(session.is_awaiting_choice());
        let shop_state = session.state().clone();
        assert_eq!(
            session.select_choice(1),
            Err(DialogueError::ChoiceUnavailable { index: 1 })
        );
        assert_eq!(
            session.select_choice(2),
            Err(DialogueError::InvalidChoiceIndex { index: 2, count: 2 })
        );
        assert_eq!(session.state(), &shop_state);
        let step = session.select_choice(0).unwrap();
        assert!(step.events.is_empty());
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("shop".to_owned()),
            }
        );
        assert!(session.is_ended());
        assert_eq!(session.state(), &shop_state);
        assert_eq!(session.select_choice(0), Err(DialogueError::DialogueEnded));
    }

    #[test]
    fn session_choice_without_next_ends_after_effects() {
        let (mut session, _) = session_new(choice_graph(), choice_initial_state());
        session.advance_page().unwrap();
        let before = session.state().clone();
        let step = session.select_choice(1).unwrap();
        assert_eq!(step.events, event_list(&["choice.coupon"]));
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("start".to_owned()),
            }
        );
        assert!(session.is_ended());
        assert_eq!(session.view(), None);
        assert!(!session.is_awaiting_choice());
        assert_eq!(session.state(), &before);
        assert_eq!(session.select_choice(0), Err(DialogueError::DialogueEnded));
    }

    fn failing_choice_graph() -> DialogueGraph {
        let mut start = make_node("start");
        start.choices = vec![
            DialogueChoice {
                text: "Bad item".to_owned(),
                next: Some("ok".to_owned()),
                condition: None,
                effects: vec![
                    DialogueEffect::SetFlag {
                        name: "partial".to_owned(),
                        value: true,
                    },
                    emit("before.fail"),
                    DialogueEffect::TakeItem {
                        name: "missing".to_owned(),
                        count: 1,
                    },
                ],
            },
            DialogueChoice {
                text: "Bad target".to_owned(),
                next: Some("failing".to_owned()),
                condition: None,
                effects: vec![
                    DialogueEffect::SetFlag {
                        name: "partial".to_owned(),
                        value: true,
                    },
                    emit("choice.ok"),
                ],
            },
            DialogueChoice {
                text: "Good".to_owned(),
                next: None,
                condition: None,
                effects: vec![
                    DialogueEffect::SetFlag {
                        name: "done".to_owned(),
                        value: true,
                    },
                    emit("good"),
                ],
            },
        ];
        let mut failing = make_node("failing");
        failing.lines = vec!["fail".to_owned()];
        failing.on_enter = vec![
            DialogueEffect::SetFlag {
                name: "entered".to_owned(),
                value: true,
            },
            emit("enter.fail"),
            DialogueEffect::TakeItem {
                name: "missing".to_owned(),
                count: 2,
            },
        ];
        let ok = make_node("ok");
        let mut graph = base_graph();
        graph.nodes = vec![start, failing, ok];
        graph
    }

    #[test]
    fn session_choice_effect_and_target_failure_roll_back() {
        let (mut session, _) = session_new(failing_choice_graph(), DialogueState::new());
        let before_state = session.state().clone();
        let before_view = session.view().unwrap().clone();
        assert_eq!(
            session.select_choice(0),
            Err(DialogueError::InsufficientItems {
                name: "missing".to_owned(),
                available: 0,
                required: 1,
            })
        );
        assert_eq!(session.state(), &before_state);
        assert_eq!(session.view(), Some(&before_view));
        assert!(!session.state().flag("partial"));

        let expected_target_error = Err(DialogueError::InsufficientItems {
            name: "missing".to_owned(),
            available: 0,
            required: 2,
        });
        assert_eq!(session.select_choice(1), expected_target_error);
        assert_eq!(session.state(), &before_state);
        assert_eq!(session.view(), Some(&before_view));
        assert!(!session.state().flag("partial"));
        assert!(!session.state().flag("entered"));
        assert_eq!(
            session.select_choice(1),
            Err(DialogueError::InsufficientItems {
                name: "missing".to_owned(),
                available: 0,
                required: 2,
            })
        );
        assert_eq!(session.state(), &before_state);
        assert_eq!(session.view(), Some(&before_view));

        let step = session.select_choice(2).unwrap();
        assert_eq!(step.events, event_list(&["good"]));
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("start".to_owned()),
            }
        );
        assert!(session.state().flag("done"));
        assert!(!session.state().flag("partial"));
        assert!(!session.state().flag("entered"));
    }

    #[test]
    fn session_linear_transition_failure_rolls_back() {
        let mut start = make_node("start");
        start.next = Some("failing".to_owned());
        let mut failing = make_node("failing");
        failing.on_enter = vec![
            DialogueEffect::SetFlag {
                name: "entered".to_owned(),
                value: true,
            },
            DialogueEffect::AddVar {
                name: "v".to_owned(),
                delta: 1,
            },
            emit("enter.fail"),
            DialogueEffect::TakeItem {
                name: "missing".to_owned(),
                count: 1,
            },
        ];
        let mut graph = base_graph();
        graph.nodes = vec![start, failing];
        let mut initial = DialogueState::new();
        initial.set_var("v", 5).unwrap();
        let (mut session, _) = session_new(graph, initial);
        let before_state = session.state().clone();
        let before_view = session.view().unwrap().clone();
        let expected = Err(DialogueError::InsufficientItems {
            name: "missing".to_owned(),
            available: 0,
            required: 1,
        });
        assert_eq!(session.advance_page(), expected);
        assert_eq!(session.state(), &before_state);
        assert_eq!(session.view(), Some(&before_view));
        assert!(!session.is_ended());
        assert_eq!(session.state().var("v"), 5);
        assert!(!session.state().flag("entered"));
        assert_eq!(
            session.advance_page(),
            Err(DialogueError::InsufficientItems {
                name: "missing".to_owned(),
                available: 0,
                required: 1,
            })
        );
        assert_eq!(session.state(), &before_state);
        assert_eq!(session.view(), Some(&before_view));
    }

    #[test]
    fn session_integer_out_of_safe_range_is_transactional() {
        let mut start = make_node("start");
        start.choices = vec![
            DialogueChoice {
                text: "Overflow".to_owned(),
                next: None,
                condition: None,
                effects: vec![
                    DialogueEffect::SetFlag {
                        name: "partial".to_owned(),
                        value: true,
                    },
                    emit("overflow"),
                    DialogueEffect::AddVar {
                        name: "max".to_owned(),
                        delta: 1,
                    },
                ],
            },
            DialogueChoice {
                text: "Recover".to_owned(),
                next: None,
                condition: None,
                effects: vec![
                    DialogueEffect::SetFlag {
                        name: "recovered".to_owned(),
                        value: true,
                    },
                    emit("ok"),
                ],
            },
        ];
        let mut graph = base_graph();
        graph.nodes = vec![start];
        let mut initial = DialogueState::new();
        initial.set_var("max", MAX_SAFE_JSON_INTEGER).unwrap();
        let (mut session, _) = session_new(graph, initial);
        let before_state = session.state().clone();
        let before_view = session.view().unwrap().clone();
        assert_eq!(
            session.select_choice(0),
            Err(DialogueError::IntegerOutOfSafeRange {
                context: "max".to_owned(),
                value: MAX_SAFE_JSON_INTEGER + 1,
            })
        );
        assert_eq!(session.state(), &before_state);
        assert_eq!(session.view(), Some(&before_view));
        assert!(!session.state().flag("partial"));
        let step = session.select_choice(1).unwrap();
        assert_eq!(step.events, event_list(&["ok"]));
        assert!(session.state().flag("recovered"));
        assert!(!session.state().flag("partial"));
        assert_eq!(session.state().var("max"), MAX_SAFE_JSON_INTEGER);
    }

    #[test]
    fn session_choice_cycle_repeats_and_reevaluates_choices() {
        let mut loop_node = make_node("loop");
        loop_node.lines = vec!["Again?".to_owned()];
        loop_node.choices = vec![
            DialogueChoice {
                text: "Again".to_owned(),
                next: Some("loop".to_owned()),
                condition: None,
                effects: vec![
                    DialogueEffect::AddVar {
                        name: "count".to_owned(),
                        delta: 1,
                    },
                    emit("loop.choice"),
                ],
            },
            DialogueChoice {
                text: "Stop".to_owned(),
                next: None,
                condition: Some(DialogueCondition::VarCompare {
                    name: "count".to_owned(),
                    op: CompareOp::Ge,
                    value: 2,
                }),
                effects: vec![emit("loop.stop")],
            },
        ];
        loop_node.on_enter = vec![
            DialogueEffect::AddVar {
                name: "entries".to_owned(),
                delta: 1,
            },
            emit("loop.enter"),
        ];
        let mut graph = base_graph();
        graph.start = Some("loop".to_owned());
        graph.nodes = vec![loop_node];
        let (mut session, start_events) = session_new(graph, DialogueState::new());
        assert_eq!(start_events, event_list(&["loop.enter"]));
        assert_eq!(session.state().var("entries"), 1);
        assert_eq!(session.state().var("count"), 0);
        assert!(session.view().unwrap().choices[0].available);
        assert!(!session.view().unwrap().choices[1].available);

        let step = session.select_choice(0).unwrap();
        assert_eq!(step.events, event_list(&["loop.choice", "loop.enter"]));
        assert_eq!(step.outcome, DialogueOutcome::WaitingForChoice);
        assert_eq!(session.state().var("entries"), 2);
        assert_eq!(session.state().var("count"), 1);
        assert!(!session.view().unwrap().choices[1].available);

        let step = session.select_choice(0).unwrap();
        assert_eq!(step.events, event_list(&["loop.choice", "loop.enter"]));
        assert_eq!(session.state().var("entries"), 3);
        assert_eq!(session.state().var("count"), 2);
        assert!(session.view().unwrap().choices[1].available);
        let step = session.select_choice(1).unwrap();
        assert_eq!(step.events, event_list(&["loop.stop"]));
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("loop".to_owned()),
            }
        );
        assert_eq!(session.state().var("entries"), 3);
        assert_eq!(session.state().var("count"), 2);
    }

    #[test]
    fn session_linear_cycle_allows_loops() {
        let mut a = make_node("a");
        a.next = Some("b".to_owned());
        a.on_enter = vec![
            DialogueEffect::AddVar {
                name: "entries".to_owned(),
                delta: 1,
            },
            emit("a.enter"),
        ];
        let mut b = make_node("b");
        b.next = Some("a".to_owned());
        b.on_enter = vec![
            DialogueEffect::AddVar {
                name: "entries".to_owned(),
                delta: 1,
            },
            emit("b.enter"),
        ];
        let mut graph = base_graph();
        graph.start = Some("a".to_owned());
        graph.nodes = vec![a, b];
        let (mut session, start_events) = session_new(graph, DialogueState::new());
        assert_eq!(start_events, event_list(&["a.enter"]));
        assert_eq!(session.state().var("entries"), 1);
        for cycle in 0..2 {
            let step = session.advance_page().unwrap();
            assert_eq!(step.events, event_list(&["b.enter"]));
            assert_eq!(step.outcome, DialogueOutcome::Continue);
            assert_eq!(session.node_id(), Some("b"));
            let step = session.advance_page().unwrap();
            assert_eq!(step.events, event_list(&["a.enter"]));
            assert_eq!(step.outcome, DialogueOutcome::Continue);
            assert_eq!(session.node_id(), Some("a"));
            assert_eq!(session.state().var("entries"), cycle * 2 + 3);
        }
        assert!(!session.is_ended());
    }

    fn restart_graph() -> DialogueGraph {
        let mut start = make_node("start");
        start.lines = vec!["start one".to_owned(), "start two".to_owned()];
        start.next = Some("next".to_owned());
        start.on_enter = vec![
            DialogueEffect::AddVar {
                name: "visits".to_owned(),
                delta: 1,
            },
            DialogueEffect::GiveItem {
                name: "key".to_owned(),
                count: 1,
            },
            DialogueEffect::SetFlag {
                name: "entered".to_owned(),
                value: true,
            },
            emit("start.enter"),
        ];
        let mut next = make_node("next");
        next.lines = vec!["next page".to_owned()];
        next.on_enter = vec![emit("next.enter")];
        let mut graph = base_graph();
        graph.nodes = vec![start, next];
        graph
    }

    #[test]
    fn session_restart_preserves_state_and_reapplies_start() {
        let mut initial = DialogueState::new();
        initial.set_flag("carry", true).unwrap();
        initial.set_var("visits", 10).unwrap();
        initial.give_item("coin", 2).unwrap();
        let (mut session, start_events) = session_new(restart_graph(), initial);
        assert_eq!(start_events, event_list(&["start.enter"]));
        assert_eq!(session.state().var("visits"), 11);
        session.advance_page().unwrap();
        let step = session.advance_page().unwrap();
        assert_eq!(step.events, event_list(&["next.enter"]));
        let step = session.advance_page().unwrap();
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("next".to_owned()),
            }
        );
        assert!(session.is_ended());

        let events = session.restart().unwrap();
        assert_eq!(events, event_list(&["start.enter"]));
        assert!(!session.is_ended());
        assert_eq!(session.node_id(), Some("start"));
        let view = session.view().unwrap();
        assert_eq!(view.page_index, 0);
        assert_eq!(view.text, "start one");
        assert_eq!(session.state().var("visits"), 12);
        assert_eq!(session.state().item_count("key"), 2);
        assert_eq!(session.state().item_count("coin"), 2);
        assert!(session.state().flag("carry"));
        assert!(session.state().flag("entered"));

        session.advance_page().unwrap();
        let events = session.restart().unwrap();
        assert_eq!(events, event_list(&["start.enter"]));
        assert_eq!(session.view().unwrap().page_index, 0);
        assert_eq!(session.state().var("visits"), 13);
        assert_eq!(session.state().item_count("key"), 3);
        session.advance_page().unwrap();
        let step = session.advance_page().unwrap();
        assert_eq!(step.events, event_list(&["next.enter"]));
        assert_eq!(session.node_id(), Some("next"));
    }

    #[test]
    fn session_restart_with_state_replaces_and_is_transactional() {
        let (mut session, _) = session_new(restart_graph(), DialogueState::new());
        session.advance_page().unwrap();
        let mut replacement = DialogueState::new();
        replacement.set_flag("fresh", true).unwrap();
        replacement.set_var("visits", 100).unwrap();
        replacement.give_item("coin", 1).unwrap();
        let events = session.restart_with_state(replacement).unwrap();
        assert_eq!(events, event_list(&["start.enter"]));
        assert_eq!(session.node_id(), Some("start"));
        assert_eq!(session.view().unwrap().page_index, 0);
        assert_eq!(session.state().var("visits"), 101);
        assert_eq!(session.state().item_count("key"), 1);
        assert_eq!(session.state().item_count("coin"), 1);
        assert!(session.state().flag("fresh"));
        assert!(!session.state().flag("carry"));
        assert!(session.state().flag("entered"));

        let mut failing_start = make_node("start");
        failing_start.on_enter = vec![
            emit("fail.enter"),
            DialogueEffect::SetFlag {
                name: "partial".to_owned(),
                value: true,
            },
            DialogueEffect::TakeItem {
                name: "token".to_owned(),
                count: 1,
            },
        ];
        let mut failing_graph = base_graph();
        failing_graph.nodes = vec![failing_start];
        let mut with_token = DialogueState::new();
        with_token.give_item("token", 1).unwrap();
        with_token.set_flag("old", true).unwrap();
        let (mut failing_session, failing_events) = session_new(failing_graph.clone(), with_token);
        assert_eq!(failing_events, event_list(&["fail.enter"]));
        failing_session.advance_page().unwrap();
        assert!(failing_session.is_ended());
        let before_state = failing_session.state().clone();
        assert_eq!(
            failing_session.restart_with_state(DialogueState::new()),
            Err(DialogueError::InsufficientItems {
                name: "token".to_owned(),
                available: 0,
                required: 1,
            })
        );
        assert!(failing_session.is_ended());
        assert_eq!(failing_session.view(), None);
        assert_eq!(failing_session.state(), &before_state);
        assert!(failing_session.state().flag("old"));
        assert_eq!(
            failing_session.restart(),
            Err(DialogueError::InsufficientItems {
                name: "token".to_owned(),
                available: 0,
                required: 1,
            })
        );
        assert!(failing_session.is_ended());
        assert_eq!(failing_session.state(), &before_state);

        let mut replacement = DialogueState::new();
        replacement.give_item("token", 1).unwrap();
        let events = failing_session.restart_with_state(replacement).unwrap();
        assert_eq!(events, event_list(&["fail.enter"]));
        assert!(!failing_session.is_ended());
        assert_eq!(failing_session.state().item_count("token"), 0);
        assert!(failing_session.state().flag("partial"));
        assert!(!failing_session.state().flag("old"));
    }

    #[test]
    fn session_new_failures_validate_and_do_not_leak_sessions() {
        let mut failing_start = make_node("start");
        failing_start.on_enter = vec![
            emit("start"),
            DialogueEffect::SetFlag {
                name: "partial".to_owned(),
                value: true,
            },
            DialogueEffect::TakeItem {
                name: "key".to_owned(),
                count: 1,
            },
        ];
        let mut graph = base_graph();
        graph.nodes = vec![failing_start];
        assert_eq!(
            DialogueSession::new(graph, DialogueState::new()).unwrap_err(),
            DialogueError::InsufficientItems {
                name: "key".to_owned(),
                available: 0,
                required: 1,
            }
        );

        let mut full_state = DialogueState::new();
        for index in 0..MAX_DIALOGUE_FLAGS {
            full_state.set_flag(&format!("f{index:04}"), true).unwrap();
        }
        let mut limit_graph = base_graph();
        limit_graph.nodes[0].on_enter = vec![
            emit("start"),
            DialogueEffect::SetFlag {
                name: "overflow".to_owned(),
                value: true,
            },
        ];
        assert_eq!(
            DialogueSession::new(limit_graph, full_state).unwrap_err(),
            DialogueError::TooManyFlags {
                count: MAX_DIALOGUE_FLAGS + 1,
                limit: MAX_DIALOGUE_FLAGS,
            }
        );

        let mut invalid = base_graph();
        invalid.nodes.clear();
        assert_eq!(
            DialogueSession::new(invalid, DialogueState::new()).unwrap_err(),
            DialogueError::EmptyNodes
        );
        let mut invalid_condition = base_graph();
        invalid_condition.nodes[0].choices.push(DialogueChoice {
            condition: Some(DialogueCondition::HasItem {
                name: "key".to_owned(),
                count: 0,
            }),
            ..make_choice("Go")
        });
        assert!(matches!(
            DialogueSession::new(invalid_condition, DialogueState::new()),
            Err(DialogueError::InvalidCondition(_))
        ));
    }

    #[test]
    fn session_state_persists_between_dialogues() {
        let mut first_graph = base_graph();
        first_graph.nodes[0].on_enter = vec![
            DialogueEffect::SetFlag {
                name: "met".to_owned(),
                value: true,
            },
            DialogueEffect::GiveItem {
                name: "key".to_owned(),
                count: 1,
            },
            emit("d1.enter"),
        ];
        let mut initial = DialogueState::new();
        initial.set_flag("carry", true).unwrap();
        initial.set_var("gold", 7).unwrap();
        initial.give_item("coin", 2).unwrap();
        let (mut first, first_events) = session_new(first_graph, initial);
        assert_eq!(first_events, event_list(&["d1.enter"]));
        first.advance_page().unwrap();
        assert!(first.is_ended());
        assert_eq!(first.state().var("gold"), 7);
        assert_eq!(first.state().item_count("key"), 1);

        let mut second = make_node("second");
        second.lines = vec!["Carry on.".to_owned()];
        second.choices = vec![
            DialogueChoice {
                text: "Use key".to_owned(),
                condition: Some(DialogueCondition::HasItem {
                    name: "key".to_owned(),
                    count: 1,
                }),
                next: Some("done".to_owned()),
                effects: vec![emit("second.key")],
            },
            DialogueChoice {
                text: "Show coin".to_owned(),
                condition: Some(DialogueCondition::HasItem {
                    name: "coin".to_owned(),
                    count: 2,
                }),
                next: None,
                effects: vec![emit("second.coin")],
            },
        ];
        second.on_enter = vec![
            DialogueEffect::AddVar {
                name: "gold".to_owned(),
                delta: 3,
            },
            emit("d2.enter"),
        ];
        let mut done = make_node("done");
        done.lines = vec!["Done.".to_owned()];
        done.on_enter = vec![
            DialogueEffect::TakeItem {
                name: "key".to_owned(),
                count: 1,
            },
            emit("d2.done"),
        ];
        let mut second_graph = base_graph();
        second_graph.start = Some("second".to_owned());
        second_graph.nodes = vec![second, done];
        let (mut second_session, second_events) = session_new(second_graph, first.state().clone());
        assert_eq!(second_events, event_list(&["d2.enter"]));
        assert_eq!(second_session.state().var("gold"), 10);
        assert!(second_session.state().flag("carry"));
        assert!(second_session.state().flag("met"));
        assert_eq!(second_session.state().item_count("coin"), 2);
        assert_eq!(second_session.state().item_count("key"), 1);
        let view = second_session.view().unwrap();
        assert_eq!(view.node_id, "second");
        assert!(view.is_last_page);
        assert!(view.choices[0].available);
        assert!(view.choices[1].available);
        let step = second_session.select_choice(0).unwrap();
        assert_eq!(step.events, event_list(&["second.key", "d2.done"]));
        assert_eq!(step.outcome, DialogueOutcome::Continue);
        assert_eq!(second_session.node_id(), Some("done"));
        assert_eq!(second_session.state().item_count("key"), 0);
        assert_eq!(first.state().var("gold"), 7);
        assert_eq!(first.state().item_count("key"), 1);
        let step = second_session.advance_page().unwrap();
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("done".to_owned()),
            }
        );
    }

    fn set_flag(name: &str, value: bool) -> DialogueEffect {
        DialogueEffect::SetFlag {
            name: name.to_owned(),
            value,
        }
    }

    fn add_var(name: &str, delta: i64) -> DialogueEffect {
        DialogueEffect::AddVar {
            name: name.to_owned(),
            delta,
        }
    }

    fn give_item(name: &str, count: u32) -> DialogueEffect {
        DialogueEffect::GiveItem {
            name: name.to_owned(),
            count,
        }
    }

    fn var_at_least(name: &str, value: i64) -> DialogueCondition {
        DialogueCondition::VarCompare {
            name: name.to_owned(),
            op: CompareOp::Ge,
            value,
        }
    }

    fn flag_is(name: &str, value: bool) -> DialogueCondition {
        DialogueCondition::Flag {
            name: name.to_owned(),
            value: Some(value),
        }
    }

    fn choice_full(
        text: &str,
        next: Option<&str>,
        condition: Option<DialogueCondition>,
        effects: Vec<DialogueEffect>,
    ) -> DialogueChoice {
        DialogueChoice {
            text: text.to_owned(),
            next: next.map(str::to_owned),
            condition,
            effects,
        }
    }

    fn determinism_graph() -> DialogueGraph {
        let mut start = make_node("start");
        start.lines = vec!["s1".to_owned(), "s2".to_owned()];
        start.choices = vec![
            choice_full(
                "buy",
                Some("mid"),
                Some(var_at_least("gold", 5)),
                vec![set_flag("bought", true), add_var("gold", -5), emit("buy")],
            ),
            choice_full(
                "free",
                Some("mid"),
                Some(flag_is("coupon", true)),
                vec![add_var("gold", 1), emit("free")],
            ),
            choice_full("no", None, Some(flag_is("locked", true)), Vec::new()),
        ];
        let mut mid = make_node("mid");
        mid.lines = vec!["m1".to_owned()];
        mid.choices = vec![
            choice_full(
                "again",
                Some("start"),
                None,
                vec![add_var("loops", 1), emit("loop")],
            ),
            choice_full(
                "finish",
                None,
                Some(flag_is("bought", true)),
                vec![emit("finish")],
            ),
        ];
        mid.on_enter = vec![give_item("bread", 1), emit("mid.enter")];
        let mut graph = base_graph();
        graph.nodes = vec![start, mid];
        graph
    }

    type DeterminismTrace = (
        Vec<DialogueEvent>,
        Vec<(Option<DialogueView>, DialogueState)>,
        Vec<Result<DialogueStep, DialogueError>>,
        DialogueState,
    );

    fn run_determinism_scenario() -> DeterminismTrace {
        let mut initial = DialogueState::new();
        initial.set_var("gold", 10).unwrap();
        initial.set_flag("coupon", false).unwrap();
        let (mut session, start_events) = session_new(determinism_graph(), initial);
        let mut snapshots = vec![(session.view().cloned(), session.state().clone())];
        let mut steps = Vec::new();
        steps.push(session.select_choice(2));
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.advance_page());
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.select_choice(3));
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.select_choice(1));
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.select_choice(0));
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.select_choice(0));
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.advance_page());
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.select_choice(0));
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.select_choice(1));
        snapshots.push((session.view().cloned(), session.state().clone()));
        steps.push(session.select_choice(0));
        let final_state = session.state().clone();
        (start_events, snapshots, steps, final_state)
    }

    #[test]
    fn effects_apply_in_declared_order() {
        let mut graph = base_graph();
        graph.nodes[0].lines = vec!["one".to_owned()];
        graph.nodes[0].on_enter = vec![
            DialogueEffect::SetVar {
                name: "n".to_owned(),
                value: 1,
            },
            add_var("n", 2),
            give_item("key", 2),
            DialogueEffect::TakeItem {
                name: "key".to_owned(),
                count: 1,
            },
            emit("a"),
            emit("b"),
        ];
        graph.nodes[0].choices = vec![choice_full(
            "Go",
            None,
            None,
            vec![add_var("n", 10), set_flag("done", true), emit("c")],
        )];
        let (mut session, start_events) = session_new(graph, DialogueState::new());
        assert_eq!(start_events, event_list(&["a", "b"]));
        assert_eq!(session.state().var("n"), 3);
        assert_eq!(session.state().item_count("key"), 1);
        let step = session.select_choice(0).unwrap();
        assert_eq!(step.events, event_list(&["c"]));
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("start".to_owned()),
            }
        );
        assert_eq!(session.state().var("n"), 13);
        assert!(session.state().flag("done"));
        assert_eq!(session.state().item_count("key"), 1);
    }

    #[test]
    fn deterministic_script_repeats_identically_for_100_runs() {
        let baseline = run_determinism_scenario();
        let baseline_debug = format!("{baseline:?}");
        assert!(baseline.0.is_empty());
        assert_eq!(baseline.1.len(), 10);
        assert_eq!(baseline.2.len(), 10);
        assert_eq!(baseline.3.var("gold"), 0);
        assert_eq!(baseline.3.var("loops"), 1);
        assert_eq!(baseline.3.item_count("bread"), 2);
        assert!(baseline.3.flag("bought"));
        assert!(!baseline.3.flag("coupon"));
        assert!(matches!(
            &baseline.2[0],
            Err(DialogueError::NotLastPage {
                page_index: 0,
                page_count: 2,
            })
        ));
        assert!(matches!(
            &baseline.2[1],
            Ok(DialogueStep {
                outcome: DialogueOutcome::WaitingForChoice,
                ..
            })
        ));
        assert!(matches!(
            &baseline.2[2],
            Err(DialogueError::InvalidChoiceIndex { index: 3, count: 3 })
        ));
        assert!(matches!(
            &baseline.2[3],
            Err(DialogueError::ChoiceUnavailable { index: 1 })
        ));
        assert!(matches!(&baseline.2[9], Err(DialogueError::DialogueEnded)));
        for _ in 0..100 {
            let trace = run_determinism_scenario();
            assert_eq!(trace, baseline);
            assert_eq!(format!("{trace:?}"), baseline_debug);
        }
    }

    #[test]
    fn error_display_covers_schema_and_graph_variants() {
        let cases: Vec<(DialogueError, &[&str])> = vec![
            (
                DialogueError::InvalidJson("boom".to_owned()),
                &["недопустимый JSON диалога", "boom"],
            ),
            (
                DialogueError::UnknownField {
                    context: "dialogue graph".to_owned(),
                    field: "extra".to_owned(),
                },
                &["неизвестное поле диалога 'extra'", "dialogue graph"],
            ),
            (
                DialogueError::UnsupportedVersion(9),
                &["неподдерживаемая версия схемы диалога 9"],
            ),
            (DialogueError::EmptyNodes, &["хотя бы один узел"]),
            (
                DialogueError::TooManyNodes {
                    count: 1025,
                    limit: 1024,
                },
                &["1025", "1024"],
            ),
            (
                DialogueError::DuplicateNode("a".to_owned()),
                &["повторяющийся ID узла диалога", "\"a\""],
            ),
            (
                DialogueError::InvalidNodeId(String::new()),
                &["недопустимый ID узла диалога"],
            ),
            (
                DialogueError::InvalidSpeaker("s".to_owned()),
                &["недопустимый говорящий диалога", "\"s\""],
            ),
            (
                DialogueError::InvalidName("x".to_owned()),
                &["недопустимое имя диалога", "\"x\""],
            ),
            (
                DialogueError::InvalidText("bad".to_owned()),
                &["недопустимый текст диалога", "bad"],
            ),
            (
                DialogueError::EmptyLines("n".to_owned()),
                &["узел диалога \"n\"", "хотя бы одну строку"],
            ),
            (DialogueError::MissingStart, &["явный стартовый узел"]),
            (
                DialogueError::UnknownStart("ghost".to_owned()),
                &["неизвестный стартовый узел диалога", "\"ghost\""],
            ),
            (
                DialogueError::UnknownNode("ghost".to_owned()),
                &["неизвестный узел диалога", "\"ghost\""],
            ),
            (
                DialogueError::UnknownNext {
                    node: "a".to_owned(),
                    next: "b".to_owned(),
                },
                &["узел диалога \"a\"", "\"b\"", "неизвестный следующий узел"],
            ),
            (
                DialogueError::TransitionConflict {
                    node: "a".to_owned(),
                },
                &["узел диалога \"a\"", "choices и next"],
            ),
        ];
        for (error, fragments) in cases {
            let text = error.to_string();
            assert!(!text.is_empty());
            for fragment in fragments {
                assert!(
                    text.contains(fragment),
                    "error {text:?} missing {fragment:?}"
                );
            }
            assert!(error.source().is_none(), "unexpected source for {error:?}");
        }
    }

    #[test]
    fn error_display_covers_graph_limit_variants() {
        let cases: Vec<(DialogueError, &[&str])> = vec![
            (
                DialogueError::TooManyChoices {
                    node: "n".to_owned(),
                    count: 17,
                    limit: 16,
                },
                &["\"n\"", "17", "16"],
            ),
            (
                DialogueError::TooManyLines {
                    node: "n".to_owned(),
                    count: 33,
                    limit: 32,
                },
                &["\"n\"", "33", "32"],
            ),
            (
                DialogueError::TooManyEffects {
                    context: "on_enter of node 'n'".to_owned(),
                    count: 33,
                    limit: 32,
                },
                &["on_enter of node 'n'", "33", "32"],
            ),
            (
                DialogueError::InvalidCondition("bad".to_owned()),
                &["недопустимое условие диалога", "bad"],
            ),
            (
                DialogueError::ConditionTooDeep {
                    depth: 17,
                    limit: 16,
                },
                &["17", "16"],
            ),
            (
                DialogueError::InvalidEffect("bad".to_owned()),
                &["недопустимый эффект диалога", "bad"],
            ),
        ];
        for (error, fragments) in cases {
            let text = error.to_string();
            assert!(!text.is_empty());
            for fragment in fragments {
                assert!(
                    text.contains(fragment),
                    "error {text:?} missing {fragment:?}"
                );
            }
            assert!(error.source().is_none(), "unexpected source for {error:?}");
        }
    }

    #[test]
    fn error_display_covers_state_and_runtime_variants() {
        let cases: Vec<(DialogueError, &[&str])> = vec![
            (
                DialogueError::TooManyFlags {
                    count: 1025,
                    limit: 1024,
                },
                &["1025", "1024"],
            ),
            (
                DialogueError::TooManyVariables {
                    count: 1025,
                    limit: 1024,
                },
                &["1025", "1024"],
            ),
            (
                DialogueError::TooManyItems {
                    count: 1025,
                    limit: 1024,
                },
                &["1025", "1024"],
            ),
            (
                DialogueError::InsufficientItems {
                    name: "key".to_owned(),
                    available: 2,
                    required: 3,
                },
                &["\"key\"", "2", "3"],
            ),
            (
                DialogueError::ArithmeticOverflow("max".to_owned()),
                &["переполнение", "\"max\""],
            ),
            (DialogueError::DialogueEnded, &["диалог завершён"]),
            (
                DialogueError::NotLastPage {
                    page_index: 0,
                    page_count: 2,
                },
                &["странице 1 из 2", "последнюю страницу"],
            ),
            (
                DialogueError::InvalidChoiceIndex { index: 4, count: 2 },
                &["4", "2"],
            ),
            (
                DialogueError::ChoiceUnavailable { index: 2 },
                &["вариант выбора 2", "недоступен"],
            ),
            (
                DialogueError::PageOutOfRange {
                    node: "n".to_owned(),
                    page: 5,
                },
                &["\"n\"", "5"],
            ),
        ];
        for (error, fragments) in cases {
            let text = error.to_string();
            for fragment in fragments {
                assert!(
                    text.contains(fragment),
                    "error {text:?} missing {fragment:?}"
                );
            }
            assert!(error.source().is_none(), "unexpected source for {error:?}");
            assert!(
                text.chars()
                    .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'),
                "display should contain Cyrillic: {text}"
            );
        }
    }

    #[test]
    fn error_source_and_from_json_error_chain() {
        let converted: DialogueError = JsonError::DuplicateKey.into();
        assert_eq!(converted, DialogueError::Json(JsonError::DuplicateKey));
        let expected = format!("ошибка JSON диалога: {}", JsonError::DuplicateKey);
        assert_eq!(converted.to_string(), expected);
        let source = converted.source().unwrap();
        assert_eq!(source.to_string(), JsonError::DuplicateKey.to_string());
        let malformed = DialogueGraph::from_json("{").unwrap_err();
        assert!(matches!(malformed, DialogueError::Json(_)));
        let malformed_text = malformed.to_string();
        assert!(malformed_text.starts_with("ошибка JSON диалога:"));
        assert!(malformed_text
            .chars()
            .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'));
        assert!(malformed.source().is_some());
        let validation =
            DialogueGraph::from_json(r#"{"version":2,"start":"a","nodes":[]}"#).unwrap_err();
        assert_eq!(validation, DialogueError::UnsupportedVersion(2));
        assert!(validation.source().is_none());
    }

    #[test]
    fn json_semantic_validation_errors_are_typed() {
        let duplicate = graph_json(&format!("{},{}", start_node_json(""), start_node_json("")));
        assert_eq!(
            parse_err(&duplicate),
            DialogueError::DuplicateNode("start".to_owned())
        );

        let empty_lines = graph_json(r#"{"id":"start","speaker":"S","lines":[]}"#);
        assert_eq!(
            parse_err(&empty_lines),
            DialogueError::EmptyLines("start".to_owned())
        );
        let bad_line = graph_json(r#"{"id":"start","speaker":"S","lines":[""]}"#);
        assert!(matches!(
            parse_err(&bad_line),
            DialogueError::InvalidText(_)
        ));
        let bad_control = graph_json(r#"{"id":"start","speaker":"S","lines":["bad\tline"]}"#);
        assert!(matches!(
            parse_err(&bad_control),
            DialogueError::InvalidText(_)
        ));

        let bad_id = graph_json(r#"{"id":"bad\nid","speaker":"S","lines":["L"]}"#);
        assert!(matches!(
            parse_err(&bad_id),
            DialogueError::InvalidNodeId(_)
        ));
        let bad_speaker = graph_json(r#"{"id":"start","speaker":"","lines":["L"]}"#);
        assert!(matches!(
            parse_err(&bad_speaker),
            DialogueError::InvalidSpeaker(_)
        ));
        let bad_portrait =
            graph_json(r#"{"id":"start","speaker":"S","portrait":"bad\np","lines":["L"]}"#);
        assert!(matches!(
            parse_err(&bad_portrait),
            DialogueError::InvalidName(_)
        ));

        let bad_node_next = start_node_json(r#","next":"ghost""#);
        assert_eq!(
            parse_err(&graph_json(&bad_node_next)),
            DialogueError::UnknownNext {
                node: "start".to_owned(),
                next: "ghost".to_owned(),
            }
        );
        let bad_choice_next = node_with_choices(r#"{"text":"Go","next":"ghost"}"#);
        assert_eq!(
            parse_err(&bad_choice_next),
            DialogueError::UnknownNext {
                node: "start".to_owned(),
                next: "ghost".to_owned(),
            }
        );
        let conflict = graph_json(
            r#"{"id":"start","speaker":"S","lines":["L"],"next":"start","choices":[{"text":"Go","next":null}]}"#,
        );
        assert_eq!(
            parse_err(&conflict),
            DialogueError::TransitionConflict {
                node: "start".to_owned(),
            }
        );
        let long_title = format!(
            r#"{{"version":1,"start":"start","title":"{}","nodes":[{}]}}"#,
            "t".repeat(MAX_DIALOGUE_TEXT_CHARS + 1),
            start_node_json("")
        );
        assert!(matches!(
            parse_err(&long_title),
            DialogueError::InvalidText(_)
        ));
        let valid_linear =
            graph_json(r#"{"id":"start","speaker":"S","lines":["L"],"next":"start","choices":[]}"#);
        assert_eq!(
            parse_ok(&valid_linear).nodes[0].next.as_deref(),
            Some("start")
        );
    }

    fn choice_cycle_doc() -> &'static str {
        r#"{
            "version": 1,
            "start": "loop",
            "nodes": [
                {
                    "id": "loop",
                    "speaker": "S",
                    "lines": ["Again?"],
                    "choices": [
                        {
                            "text": "Again",
                            "next": "loop",
                            "effects": [{"type": "add_var", "name": "count", "delta": 1}]
                        },
                        {
                            "text": "Leave",
                            "next": null,
                            "condition": {
                                "type": "var_compare",
                                "name": "count",
                                "op": "ge",
                                "value": 2
                            },
                            "effects": [{"type": "emit_event", "name": "leave"}]
                        }
                    ]
                }
            ]
        }"#
    }

    #[test]
    fn linear_and_choice_cycles_are_valid_and_round_trip_json() {
        let linear_doc = r#"{
            "version": 1,
            "start": "a",
            "nodes": [
                {
                    "id": "a",
                    "speaker": "S",
                    "lines": ["A"],
                    "next": "b",
                    "on_enter": [
                        {"type": "add_var", "name": "steps", "delta": 1},
                        {"type": "emit_event", "name": "a.enter"}
                    ]
                },
                {
                    "id": "b",
                    "speaker": "S",
                    "lines": ["B"],
                    "next": "a",
                    "on_enter": [
                        {"type": "add_var", "name": "steps", "delta": 1},
                        {"type": "emit_event", "name": "b.enter"}
                    ]
                }
            ]
        }"#;
        let linear = parse_ok(linear_doc);
        assert_eq!(linear.validate(), Ok(()));
        let linear_json = linear.to_json().unwrap();
        let linear_reparsed = parse_ok(&linear_json);
        assert_eq!(linear_reparsed, linear);
        assert_eq!(linear_reparsed.to_json().unwrap(), linear_json);

        let (mut session, start_events) = session_new(linear, DialogueState::new());
        assert_eq!(start_events, event_list(&["a.enter"]));
        assert_eq!(session.node_id(), Some("a"));
        assert_eq!(session.state().var("steps"), 1);
        let mut expected_events = [vec!["b.enter"], vec!["a.enter"], vec!["b.enter"]].into_iter();
        for _ in 0..3 {
            let step = session.advance_page().unwrap();
            let expected = expected_events.next().unwrap();
            assert_eq!(step.events, event_list(&expected));
            assert_eq!(step.outcome, DialogueOutcome::Continue);
        }
        assert_eq!(session.node_id(), Some("b"));
        assert_eq!(session.state().var("steps"), 4);
        assert!(!session.is_ended());

        let choice_cycle = parse_ok(choice_cycle_doc());
        assert_eq!(choice_cycle.validate(), Ok(()));
        let choice_json = choice_cycle.to_json().unwrap();
        let choice_reparsed = parse_ok(&choice_json);
        assert_eq!(choice_reparsed, choice_cycle);
        assert_eq!(choice_reparsed.to_json().unwrap(), choice_json);

        let (mut choice_session, _) = session_new(choice_cycle, DialogueState::new());
        assert_eq!(
            choice_session.select_choice(1),
            Err(DialogueError::ChoiceUnavailable { index: 1 })
        );
        let step = choice_session.select_choice(0).unwrap();
        assert_eq!(step.outcome, DialogueOutcome::WaitingForChoice);
        assert_eq!(choice_session.node_id(), Some("loop"));
        assert_eq!(choice_session.state().var("count"), 1);
        let step = choice_session.select_choice(0).unwrap();
        assert_eq!(step.outcome, DialogueOutcome::WaitingForChoice);
        assert_eq!(choice_session.state().var("count"), 2);
        let step = choice_session.select_choice(1).unwrap();
        assert_eq!(step.events, event_list(&["leave"]));
        assert_eq!(
            step.outcome,
            DialogueOutcome::Ended {
                node: Some("loop".to_owned()),
            }
        );

        let two_node_choice_cycle = graph_json(
            r#"
            {"id":"start","speaker":"S","lines":["A"],
             "choices":[{"text":"To B","next":"b"},{"text":"Stay","next":"start"}]},
            {"id":"b","speaker":"S","lines":["B"],
             "choices":[{"text":"Back","next":"start"},{"text":"End","next":null}]}
            "#,
        );
        let graph = parse_ok(&two_node_choice_cycle);
        let json = graph.to_json().unwrap();
        assert_eq!(parse_ok(&json), graph);
    }

    #[test]
    fn unreachable_nodes_are_diagnosed_by_bfs_and_strict_check() {
        let reachable_doc = graph_json(
            r#"
            {"id":"start","speaker":"S","lines":["L"],"next":null,
             "choices":[{"text":"Left","next":"left"},{"text":"Right","next":"right"}]},
            {"id":"left","speaker":"S","lines":["L"],"next":"tail"},
            {"id":"tail","speaker":"S","lines":["L"],"next":null},
            {"id":"right","speaker":"S","lines":["L"],"next":"start"}
            "#,
        );
        let reachable = parse_ok(&reachable_doc);
        assert_eq!(reachable.validate(), Ok(()));
        assert_eq!(reachable.validate_reachability(), Ok(()));
        assert!(reachable.unreachable_nodes().is_empty());
        let reachable_json = reachable.to_json().unwrap();
        let reachable_reparsed = parse_ok(&reachable_json);
        assert_eq!(reachable_reparsed, reachable);
        assert_eq!(reachable_reparsed.to_json().unwrap(), reachable_json);

        let mut isolated = reachable.clone();
        isolated.nodes.push(make_node("island"));
        assert_eq!(isolated.validate(), Ok(()));
        assert_eq!(isolated.unreachable_nodes(), vec!["island".to_owned()]);
        assert_eq!(
            isolated.validate_reachability(),
            Err(DialogueError::UnreachableNode("island".to_owned()))
        );
        let isolated_json = isolated.to_json().unwrap();
        let isolated_reparsed = parse_ok(&isolated_json);
        assert_eq!(isolated_reparsed, isolated);
        assert_eq!(
            isolated_reparsed.unreachable_nodes(),
            vec!["island".to_owned()]
        );

        let mut disconnected_cycle = base_graph();
        let mut first = make_node("first");
        first.next = Some("second".to_owned());
        let mut second = make_node("second");
        second.next = Some("first".to_owned());
        disconnected_cycle.nodes.push(first);
        disconnected_cycle.nodes.push(second);
        assert_eq!(disconnected_cycle.validate(), Ok(()));
        assert_eq!(
            disconnected_cycle.unreachable_nodes(),
            vec!["first".to_owned(), "second".to_owned()]
        );
        assert_eq!(
            disconnected_cycle.validate_reachability(),
            Err(DialogueError::UnreachableNode("first".to_owned()))
        );

        let json_unreachable = graph_json(
            r#"
            {"id":"start","speaker":"S","lines":["L"],"next":"reachable"},
            {"id":"reachable","speaker":"S","lines":["L"]},
            {"id":"island","speaker":"S","lines":["L"]}
            "#,
        );
        let parsed_unreachable = parse_ok(&json_unreachable);
        assert_eq!(parsed_unreachable.validate(), Ok(()));
        assert_eq!(
            parsed_unreachable.unreachable_nodes(),
            vec!["island".to_owned()]
        );
        assert_eq!(
            parsed_unreachable.validate_reachability(),
            Err(DialogueError::UnreachableNode("island".to_owned()))
        );

        let json_choice_only_unreachable = graph_json(
            r#"
            {"id":"start","speaker":"S","lines":["L"],"next":null,
             "choices":[{"text":"Go","next":"target"}]},
            {"id":"target","speaker":"S","lines":["L"]},
            {"id":"orphan","speaker":"S","lines":["L"]}
            "#,
        );
        let parsed_choice_only = parse_ok(&json_choice_only_unreachable);
        assert_eq!(parsed_choice_only.validate(), Ok(()));
        assert_eq!(
            parsed_choice_only.unreachable_nodes(),
            vec!["orphan".to_owned()]
        );
        assert_eq!(
            parsed_choice_only.validate_reachability(),
            Err(DialogueError::UnreachableNode("orphan".to_owned()))
        );

        let mut missing_start = base_graph();
        missing_start.nodes.push(make_node("orphan"));
        missing_start.start = None;
        assert_eq!(
            missing_start.unreachable_nodes(),
            vec!["start".to_owned(), "orphan".to_owned()]
        );
        assert_eq!(
            missing_start.validate_reachability(),
            Err(DialogueError::MissingStart)
        );

        let error = DialogueError::UnreachableNode("island".to_owned());
        let text = error.to_string();
        assert!(text.contains("недостижим"), "unexpected message: {text}");
        assert!(text.contains("\"island\""), "unexpected message: {text}");
        assert!(error.source().is_none());
    }

    #[test]
    fn json_rejects_non_finite_and_out_of_range_numbers() {
        let nan_cases = [
            r#"{"version":1,"start":"s","nodes":[{"id":"s","speaker":"S","lines":["L"],"on_enter":[{"type":"set_var","name":"v","value":NaN}]}]}"#,
            r#"{"version":1,"start":"s","nodes":[{"id":"s","speaker":"S","lines":["L"],"on_enter":[{"type":"set_var","name":"v","value":Infinity}]}]}"#,
            r#"{"version":1,"start":"s","nodes":[{"id":"s","speaker":"S","lines":["L"],"on_enter":[{"type":"set_var","name":"v","value":-Infinity}]}]}"#,
        ];
        for doc in nan_cases {
            let err = parse_err(doc);
            assert!(
                matches!(err, DialogueError::InvalidJson(_) | DialogueError::Json(_)),
                "unexpected error for non-finite token: {err:?}"
            );
        }

        let overflow_i64 = graph_json(
            r#"{"id":"start","speaker":"S","lines":["L"],"on_enter":[{"type":"set_var","name":"v","value":9007199254740992}]}"#,
        );
        assert!(matches!(
            parse_err(&overflow_i64),
            DialogueError::InvalidEffect(_)
        ));

        let negative_overflow_i64 = graph_json(
            r#"{"id":"start","speaker":"S","lines":["L"],"on_enter":[{"type":"set_var","name":"v","value":-9007199254740992}]}"#,
        );
        assert!(matches!(
            parse_err(&negative_overflow_i64),
            DialogueError::InvalidEffect(_)
        ));

        let float_value = graph_json(
            r#"{"id":"start","speaker":"S","lines":["L"],"on_enter":[{"type":"set_var","name":"v","value":1.5}]}"#,
        );
        assert!(matches!(
            parse_err(&float_value),
            DialogueError::InvalidEffect(_)
        ));

        let bad_u32 = graph_json(
            r#"{"id":"start","speaker":"S","lines":["L"],"on_enter":[{"type":"give_item","name":"i","count":4294967296}]}"#,
        );
        assert!(matches!(
            parse_err(&bad_u32),
            DialogueError::InvalidEffect(_)
        ));

        let bad_condition = graph_json(
            r#"{"id":"start","speaker":"S","lines":["L"],"choices":[{"text":"x","next":null,"condition":{"type":"var_compare","name":"v","op":"==","value":1.25}}]}"#,
        );
        assert!(matches!(
            parse_err(&bad_condition),
            DialogueError::InvalidCondition(_)
        ));
    }

    #[test]
    fn graph_validation_rejects_limits_duplicates_and_bad_refs() {
        let duplicate = graph_json(
            r#"
            {"id":"start","speaker":"S","lines":["A"]},
            {"id":"start","speaker":"S","lines":["B"]}
            "#,
        );
        assert!(matches!(
            parse_err(&duplicate),
            DialogueError::DuplicateNode(id) if id == "start"
        ));

        let unknown_next =
            graph_json(r#"{"id":"start","speaker":"S","lines":["A"],"next":"missing"}"#);
        assert!(matches!(
            parse_err(&unknown_next),
            DialogueError::UnknownNext { node, next } if node == "start" && next == "missing"
        ));

        let unknown_choice_next = graph_json(
            r#"{"id":"start","speaker":"S","lines":["A"],"choices":[{"text":"x","next":"missing"}]}"#,
        );
        assert!(matches!(
            parse_err(&unknown_choice_next),
            DialogueError::UnknownNext { node, next } if node == "start" && next == "missing"
        ));

        let too_many_lines = {
            let mut node = make_node("start");
            node.lines = (0..=MAX_DIALOGUE_LINES)
                .map(|index| format!("line {index}"))
                .collect();
            let mut graph = base_graph();
            graph.nodes = vec![node];
            graph
        };
        assert!(matches!(
            too_many_lines.validate(),
            Err(DialogueError::TooManyLines { node, count, limit })
                if node == "start" && count == MAX_DIALOGUE_LINES + 1 && limit == MAX_DIALOGUE_LINES
        ));

        let too_many_choices = {
            let mut node = make_node("start");
            node.choices = (0..=MAX_DIALOGUE_CHOICES)
                .map(|index| DialogueChoice {
                    text: format!("c{index}"),
                    next: None,
                    condition: None,
                    effects: Vec::new(),
                })
                .collect();
            let mut graph = base_graph();
            graph.nodes = vec![node];
            graph
        };
        assert!(matches!(
            too_many_choices.validate(),
            Err(DialogueError::TooManyChoices { node, count, limit })
                if node == "start" && count == MAX_DIALOGUE_CHOICES + 1 && limit == MAX_DIALOGUE_CHOICES
        ));

        let too_many_effects = {
            let mut node = make_node("start");
            node.on_enter = (0..=MAX_DIALOGUE_EFFECTS)
                .map(|index| DialogueEffect::SetFlag {
                    name: format!("f{index}"),
                    value: true,
                })
                .collect();
            let mut graph = base_graph();
            graph.nodes = vec![node];
            graph
        };
        assert!(matches!(
            too_many_effects.validate(),
            Err(DialogueError::TooManyEffects { context, count, limit })
                if context == "on_enter of node 'start'"
                    && count == MAX_DIALOGUE_EFFECTS + 1
                    && limit == MAX_DIALOGUE_EFFECTS
        ));

        let bad_name = graph_json(r#"{"id":"bad\nname","speaker":"S","lines":["A"]}"#);
        assert!(matches!(
            parse_err(&bad_name),
            DialogueError::InvalidNodeId(id) if id == "bad\nname"
        ));

        let bad_text = graph_json(r#"{"id":"start","speaker":"S","lines":[""]}"#);
        assert!(matches!(
            parse_err(&bad_text),
            DialogueError::InvalidText(_)
        ));

        let mut deep = DialogueCondition::Flag {
            name: "f".to_owned(),
            value: Some(true),
        };
        for _ in 1..MAX_DIALOGUE_CONDITION_DEPTH {
            deep = DialogueCondition::Not(Box::new(deep));
        }
        assert!(deep.evaluate(&DialogueState::new()).is_ok());
        let too_deep = DialogueCondition::Not(Box::new(deep));
        assert!(matches!(
            too_deep.evaluate(&DialogueState::new()),
            Err(DialogueError::ConditionTooDeep { depth, limit })
                if depth == MAX_DIALOGUE_CONDITION_DEPTH + 1 && limit == MAX_DIALOGUE_CONDITION_DEPTH
        ));
    }

    #[test]
    fn expanded_limits_roundtrip_and_old_boundaries_are_accepted() {
        // Values above the old limits must now be accepted and round-trip deterministically.
        let long_text = "x".repeat(MAX_DIALOGUE_TEXT_CHARS);
        let graph = DialogueGraph {
            version: DIALOGUE_SCHEMA_VERSION,
            start: Some("start".to_owned()),
            title: Some("t".repeat(MAX_DIALOGUE_TEXT_CHARS)),
            nodes: vec![
                DialogueNode {
                    id: "start".to_owned(),
                    speaker: "S".repeat(MAX_DIALOGUE_NAME_CHARS),
                    portrait: Some("P".repeat(MAX_DIALOGUE_NAME_CHARS)),
                    lines: (0..MAX_DIALOGUE_LINES)
                        .map(|i| {
                            if i == 0 {
                                long_text.clone()
                            } else {
                                format!("line {i}")
                            }
                        })
                        .collect(),
                    next: None,
                    choices: (0..MAX_DIALOGUE_CHOICES)
                        .map(|i| DialogueChoice {
                            text: format!("choice {i} {}", "c".repeat(32)),
                            next: None,
                            condition: if i == 0 {
                                Some(nested_not_condition(MAX_DIALOGUE_CONDITION_DEPTH))
                            } else {
                                None
                            },
                            effects: (0..MAX_DIALOGUE_EFFECTS)
                                .map(|j| DialogueEffect::EmitEvent {
                                    name: format!("evt_{i}_{j}"),
                                })
                                .collect(),
                        })
                        .collect(),
                    on_enter: (0..MAX_DIALOGUE_EFFECTS)
                        .map(|i| DialogueEffect::SetFlag {
                            name: format!("f_{i}"),
                            value: true,
                        })
                        .collect(),
                },
                DialogueNode {
                    id: "end".to_owned(),
                    speaker: "N".to_owned(),
                    portrait: None,
                    lines: vec!["bye".to_owned()],
                    next: None,
                    choices: Vec::new(),
                    on_enter: Vec::new(),
                },
            ],
        };
        graph.validate().expect("expanded graph validates");

        let json = graph.to_json().expect("serialize");
        let reparsed = DialogueGraph::from_json(&json).expect("parse back");
        assert_eq!(reparsed, graph);
        let json2 = reparsed.to_json().expect("serialize again");
        assert_eq!(json2, json);
    }

    #[test]
    fn dialogue_parse_benchmark_smoke() {
        let json = SAMPLE_JSON;
        let mut checksum: u64 = 0;
        for _ in 0..128 {
            let graph = DialogueGraph::from_json(json).expect("sample graph parses");
            let serialized = graph.to_json().expect("sample graph serializes");
            let reparsed =
                DialogueGraph::from_json(&serialized).expect("serialized graph reparses");
            checksum = checksum
                .wrapping_mul(131)
                .wrapping_add(graph.nodes.len() as u64);
            checksum = checksum
                .wrapping_mul(131)
                .wrapping_add(reparsed.nodes.len() as u64);
            checksum = checksum
                .wrapping_mul(131)
                .wrapping_add(serialized.len() as u64);
            assert_eq!(reparsed, graph);
        }
        // Deterministic checksum for 128 parse/serialize round-trips of SAMPLE_JSON.
        assert!(checksum > 0);
    }
}
