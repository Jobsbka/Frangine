use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

use crate::navgrid::{NavGrid, NavPoint};

/// Maximum number of keys in a [`Blackboard`].
pub const MAX_BLACKBOARD_KEYS: usize = 4096;
/// Maximum key length in Unicode scalar values.
pub const MAX_BLACKBOARD_KEY_LEN: usize = 256;
/// Maximum number of nodes in a behavior tree.
pub const MAX_BT_NODES: usize = 4096;
/// Maximum behavior tree nesting depth (root depth is 1).
pub const MAX_BT_DEPTH: usize = 64;
/// Maximum number of children in a composite node.
pub const MAX_BT_CHILDREN: usize = 256;
/// Maximum number of waypoints accepted by [`follow_path`].
pub const MAX_FOLLOW_PATH_WAYPOINTS: usize = 262_144;
/// Maximum number of points stored in an [`AiValue::Path`].
pub const MAX_PATH_POINTS: usize = 262_144;

/// Typed AI module errors.
#[derive(Clone, Debug, PartialEq)]
pub enum AiError {
    /// Behavior tree structure or runtime configuration is invalid.
    InvalidTree(String),
    /// Behavior tree nesting exceeds the configured limit.
    TooDeep { depth: usize, limit: usize },
    /// Behavior tree node count exceeds the configured limit.
    TooManyNodes { count: usize, limit: usize },
    /// Blackboard key count exceeds the configured limit.
    TooManyKeys { count: usize, limit: usize },
    /// A required blackboard key is missing.
    MissingKey(String),
    /// Blackboard value type does not match the requested operation.
    TypeMismatch {
        key: String,
        expected: &'static str,
        actual: &'static str,
    },
    /// A numeric input is NaN or infinite.
    NonFinite(&'static str),
    /// A parameter is invalid.
    InvalidParameter(String),
    /// A runtime or configuration limit was exceeded.
    LimitExceeded(String),
}

impl fmt::Display for AiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTree(msg) => write!(f, "invalid behavior tree: {msg}"),
            Self::TooDeep { depth, limit } => {
                write!(f, "behavior tree depth {depth} exceeds limit {limit}")
            }
            Self::TooManyNodes { count, limit } => {
                write!(f, "behavior tree node count {count} exceeds limit {limit}")
            }
            Self::TooManyKeys { count, limit } => {
                write!(f, "blackboard key count {count} exceeds limit {limit}")
            }
            Self::MissingKey(key) => write!(f, "missing blackboard key: {key}"),
            Self::TypeMismatch {
                key,
                expected,
                actual,
            } => write!(
                f,
                "blackboard type mismatch for key '{key}': expected {expected}, got {actual}"
            ),
            Self::NonFinite(name) => write!(f, "non-finite value: {name}"),
            Self::InvalidParameter(msg) => write!(f, "invalid AI parameter: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "AI limit exceeded: {msg}"),
        }
    }
}

impl Error for AiError {}

fn validate_finite_f32(value: f32, name: &'static str) -> Result<(), AiError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(AiError::NonFinite(name))
    }
}

fn validate_finite_vec2(value: [f32; 2], name: &'static str) -> Result<(), AiError> {
    validate_finite_f32(value[0], name)?;
    validate_finite_f32(value[1], name)
}

fn validate_finite_vec3(value: [f32; 3], name: &'static str) -> Result<(), AiError> {
    validate_finite_f32(value[0], name)?;
    validate_finite_f32(value[1], name)?;
    validate_finite_f32(value[2], name)
}

fn validate_key(key: &str) -> Result<(), AiError> {
    if key.is_empty() {
        return Err(AiError::InvalidParameter(
            "blackboard key must not be empty".to_owned(),
        ));
    }
    let len = key.chars().count();
    if len > MAX_BLACKBOARD_KEY_LEN {
        return Err(AiError::LimitExceeded(format!(
            "blackboard key length {len} exceeds MAX_BLACKBOARD_KEY_LEN {MAX_BLACKBOARD_KEY_LEN}"
        )));
    }
    Ok(())
}

/// A typed blackboard value.
#[derive(Clone, Debug, PartialEq)]
pub enum AiValue {
    Bool(bool),
    Int(i64),
    Float(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    /// A 2D path as a list of waypoints.
    Path(Vec<[f32; 2]>),
    /// Perception stimuli list (validated, bounded).
    Stimuli(Vec<Stimulus>),
}

impl AiValue {
    /// Returns a stable type name for diagnostics.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Vec2(_) => "vec2",
            Self::Vec3(_) => "vec3",
            Self::Path(_) => "path",
            Self::Stimuli(_) => "stimuli",
        }
    }

    fn validate_finite(&self) -> Result<(), AiError> {
        match self {
            Self::Bool(_) | Self::Int(_) => Ok(()),
            Self::Float(v) => validate_finite_f32(*v, "blackboard float"),
            Self::Vec2(v) => validate_finite_vec2(*v, "blackboard vec2"),
            Self::Vec3(v) => validate_finite_vec3(*v, "blackboard vec3"),
            Self::Path(points) => {
                if points.len() > MAX_PATH_POINTS {
                    return Err(AiError::LimitExceeded(format!(
                        "path point count {} exceeds MAX_PATH_POINTS {}",
                        points.len(),
                        MAX_PATH_POINTS
                    )));
                }
                for point in points {
                    validate_finite_vec2(*point, "blackboard path point")?;
                }
                Ok(())
            }
            Self::Stimuli(stimuli) => {
                if stimuli.len() > MAX_PERCEPTION_STIMULI {
                    return Err(AiError::LimitExceeded(format!(
                        "stimulus count {} exceeds MAX_PERCEPTION_STIMULI {}",
                        stimuli.len(),
                        MAX_PERCEPTION_STIMULI
                    )));
                }
                for stimulus in stimuli {
                    stimulus.validate()?;
                }
                Ok(())
            }
        }
    }
}

/// Deterministic blackboard storage for AI state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Blackboard {
    values: BTreeMap<String, AiValue>,
}

impl Blackboard {
    /// Creates an empty blackboard.
    #[must_use]
    pub fn new() -> Self {
        Self {
            values: BTreeMap::new(),
        }
    }

    /// Returns the number of stored keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` when no keys are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns `true` when the key exists.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.values.contains_key(key)
    }

    /// Returns a value by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&AiValue> {
        self.values.get(key)
    }

    /// Inserts or replaces a value after validation.
    pub fn set(&mut self, key: impl Into<String>, value: AiValue) -> Result<(), AiError> {
        let key = key.into();
        validate_key(&key)?;
        value.validate_finite()?;
        if !self.values.contains_key(&key) && self.values.len() >= MAX_BLACKBOARD_KEYS {
            return Err(AiError::TooManyKeys {
                count: self.values.len().saturating_add(1),
                limit: MAX_BLACKBOARD_KEYS,
            });
        }
        self.values.insert(key, value);
        Ok(())
    }

    /// Removes a key and returns its value if present.
    pub fn remove(&mut self, key: &str) -> Option<AiValue> {
        self.values.remove(key)
    }

    /// Clears all keys.
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// Returns a bool value or a typed error.
    pub fn get_bool(&self, key: &str) -> Result<bool, AiError> {
        match self.get_checked(key)? {
            AiValue::Bool(v) => Ok(*v),
            other => Err(type_mismatch(key, "bool", other.type_name())),
        }
    }

    /// Returns an integer value or a typed error.
    pub fn get_int(&self, key: &str) -> Result<i64, AiError> {
        match self.get_checked(key)? {
            AiValue::Int(v) => Ok(*v),
            other => Err(type_mismatch(key, "int", other.type_name())),
        }
    }

    /// Returns a float value or a typed error.
    pub fn get_float(&self, key: &str) -> Result<f32, AiError> {
        match self.get_checked(key)? {
            AiValue::Float(v) => Ok(*v),
            other => Err(type_mismatch(key, "float", other.type_name())),
        }
    }

    /// Returns a vec2 value or a typed error.
    pub fn get_vec2(&self, key: &str) -> Result<[f32; 2], AiError> {
        match self.get_checked(key)? {
            AiValue::Vec2(v) => Ok(*v),
            other => Err(type_mismatch(key, "vec2", other.type_name())),
        }
    }

    /// Returns a vec3 value or a typed error.
    pub fn get_vec3(&self, key: &str) -> Result<[f32; 3], AiError> {
        match self.get_checked(key)? {
            AiValue::Vec3(v) => Ok(*v),
            other => Err(type_mismatch(key, "vec3", other.type_name())),
        }
    }

    /// Returns a path value or a typed error.
    pub fn get_path(&self, key: &str) -> Result<&[[f32; 2]], AiError> {
        match self.get_checked(key)? {
            AiValue::Path(v) => Ok(v.as_slice()),
            other => Err(type_mismatch(key, "path", other.type_name())),
        }
    }

    /// Inserts or replaces a path value after validation.
    pub fn set_path(&mut self, key: impl Into<String>, path: Vec<[f32; 2]>) -> Result<(), AiError> {
        self.set(key, AiValue::Path(path))
    }

    /// Returns a stimuli list or a typed error.
    pub fn get_stimuli(&self, key: &str) -> Result<&[Stimulus], AiError> {
        match self.get_checked(key)? {
            AiValue::Stimuli(v) => Ok(v.as_slice()),
            other => Err(type_mismatch(key, "stimuli", other.type_name())),
        }
    }

    /// Inserts or replaces a stimuli list after validation.
    pub fn set_stimuli(
        &mut self,
        key: impl Into<String>,
        stimuli: Vec<Stimulus>,
    ) -> Result<(), AiError> {
        self.set(key, AiValue::Stimuli(stimuli))
    }

    fn get_checked(&self, key: &str) -> Result<&AiValue, AiError> {
        self.values
            .get(key)
            .ok_or_else(|| AiError::MissingKey(key.to_owned()))
    }
}

fn type_mismatch(key: &str, expected: &'static str, actual: &'static str) -> AiError {
    AiError::TypeMismatch {
        key: key.to_owned(),
        expected,
        actual,
    }
}

/// Behavior tree tick result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BtStatus {
    Success,
    Failure,
    Running,
}

/// Comparison operator for blackboard conditions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareOp {
    Eq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
}

/// A deterministic blackboard comparison.
#[derive(Clone, Debug, PartialEq)]
pub struct CompareCondition {
    pub key: String,
    pub op: CompareOp,
    pub value: AiValue,
}

impl CompareCondition {
    pub fn validate(&self) -> Result<(), AiError> {
        validate_key(&self.key)?;
        self.value.validate_finite()?;
        match (&self.op, &self.value) {
            (CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge, AiValue::Bool(_)) => {
                Err(AiError::InvalidParameter(
                    "ordered comparison is not supported for bool".to_owned(),
                ))
            }
            (
                CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge,
                AiValue::Vec2(_) | AiValue::Vec3(_),
            ) => Err(AiError::InvalidParameter(
                "ordered comparison is not supported for vec2/vec3".to_owned(),
            )),
            (CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge, AiValue::Path(_)) => {
                Err(AiError::InvalidParameter(
                    "ordered comparison is not supported for path".to_owned(),
                ))
            }
            (
                CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge,
                AiValue::Stimuli(_),
            ) => Err(AiError::InvalidParameter(
                "ordered comparison is not supported for stimuli".to_owned(),
            )),
            _ => Ok(()),
        }
    }

    fn evaluate(&self, bb: &Blackboard) -> Result<bool, AiError> {
        let actual = bb.get_checked(&self.key)?;
        compare_values(actual, self.op, &self.value, &self.key)
    }
}

fn paths_equal_by_bits(a: &[[f32; 2]], b: &[[f32; 2]]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (pa, pb) in a.iter().zip(b.iter()) {
        if pa[0].to_bits() != pb[0].to_bits() || pa[1].to_bits() != pb[1].to_bits() {
            return false;
        }
    }
    true
}

fn stimuli_equal_by_bits(a: &[Stimulus], b: &[Stimulus]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for (sa, sb) in a.iter().zip(b.iter()) {
        if sa.id != sb.id
            || sa.kind != sb.kind
            || sa.position[0].to_bits() != sb.position[0].to_bits()
            || sa.position[1].to_bits() != sb.position[1].to_bits()
            || sa.strength.to_bits() != sb.strength.to_bits()
            || sa.radius.to_bits() != sb.radius.to_bits()
        {
            return false;
        }
    }
    true
}

fn compare_values(
    actual: &AiValue,
    op: CompareOp,
    expected: &AiValue,
    key: &str,
) -> Result<bool, AiError> {
    match (actual, expected) {
        (AiValue::Bool(a), AiValue::Bool(b)) => Ok(match op {
            CompareOp::Eq => a == b,
            CompareOp::NotEq => a != b,
            CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
                return Err(AiError::InvalidParameter(
                    "ordered comparison is not supported for bool".to_owned(),
                ))
            }
        }),
        (AiValue::Int(a), AiValue::Int(b)) => Ok(match op {
            CompareOp::Eq => a == b,
            CompareOp::NotEq => a != b,
            CompareOp::Lt => a < b,
            CompareOp::Le => a <= b,
            CompareOp::Gt => a > b,
            CompareOp::Ge => a >= b,
        }),
        (AiValue::Float(a), AiValue::Float(b)) => {
            // Values are validated finite on insertion/condition validation.
            let ord = a.total_cmp(b);
            Ok(match op {
                CompareOp::Eq => ord == std::cmp::Ordering::Equal,
                CompareOp::NotEq => ord != std::cmp::Ordering::Equal,
                CompareOp::Lt => ord == std::cmp::Ordering::Less,
                CompareOp::Le => ord != std::cmp::Ordering::Greater,
                CompareOp::Gt => ord == std::cmp::Ordering::Greater,
                CompareOp::Ge => ord != std::cmp::Ordering::Less,
            })
        }
        (AiValue::Vec2(a), AiValue::Vec2(b)) => Ok(match op {
            CompareOp::Eq => a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits(),
            CompareOp::NotEq => {
                !(a[0].to_bits() == b[0].to_bits() && a[1].to_bits() == b[1].to_bits())
            }
            CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
                return Err(AiError::InvalidParameter(
                    "ordered comparison is not supported for vec2".to_owned(),
                ))
            }
        }),
        (AiValue::Vec3(a), AiValue::Vec3(b)) => Ok(match op {
            CompareOp::Eq => {
                a[0].to_bits() == b[0].to_bits()
                    && a[1].to_bits() == b[1].to_bits()
                    && a[2].to_bits() == b[2].to_bits()
            }
            CompareOp::NotEq => {
                !(a[0].to_bits() == b[0].to_bits()
                    && a[1].to_bits() == b[1].to_bits()
                    && a[2].to_bits() == b[2].to_bits())
            }
            CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
                return Err(AiError::InvalidParameter(
                    "ordered comparison is not supported for vec3".to_owned(),
                ))
            }
        }),
        (AiValue::Path(a), AiValue::Path(b)) => Ok(match op {
            CompareOp::Eq => paths_equal_by_bits(a, b),
            CompareOp::NotEq => !paths_equal_by_bits(a, b),
            CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
                return Err(AiError::InvalidParameter(
                    "ordered comparison is not supported for path".to_owned(),
                ))
            }
        }),
        (AiValue::Stimuli(a), AiValue::Stimuli(b)) => Ok(match op {
            CompareOp::Eq => stimuli_equal_by_bits(a, b),
            CompareOp::NotEq => !stimuli_equal_by_bits(a, b),
            CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
                return Err(AiError::InvalidParameter(
                    "ordered comparison is not supported for stimuli".to_owned(),
                ))
            }
        }),
        _ => Err(AiError::TypeMismatch {
            key: key.to_owned(),
            expected: expected.type_name(),
            actual: actual.type_name(),
        }),
    }
}

/// Runtime state for actions that span multiple ticks.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionRuntime {
    pub elapsed: f32,
}

/// Fallback status for [`BtNode::UtilitySelect`] when no action can be selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UtilitySelectFallback {
    /// Return [`BtStatus::Failure`] when selection is unavailable.
    Failure,
    /// Return [`BtStatus::Success`] when selection is unavailable.
    Success,
}

impl Default for ActionRuntime {
    fn default() -> Self {
        Self { elapsed: 0.0 }
    }
}

impl ActionRuntime {
    fn reset(&mut self) {
        self.elapsed = 0.0;
    }
}

/// Built-in deterministic behavior tree actions.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    SetBool {
        key: String,
        value: bool,
    },
    SetInt {
        key: String,
        value: i64,
    },
    SetFloat {
        key: String,
        value: f32,
    },
    ClearKey {
        key: String,
    },
    /// Returns Running until accumulated dt reaches `seconds`, then Success.
    Wait {
        seconds: f32,
    },
    /// Moves a Vec2 blackboard position toward a Vec2 target by `speed * dt`.
    /// Succeeds when within `arrive_radius`.
    MoveToward {
        position_key: String,
        target_key: String,
        speed: f32,
        arrive_radius: f32,
    },
}

impl Action {
    fn validate(&self) -> Result<(), AiError> {
        match self {
            Self::SetBool { key, .. } | Self::SetInt { key, .. } | Self::ClearKey { key } => {
                validate_key(key)
            }
            Self::SetFloat { key, value } => {
                validate_key(key)?;
                validate_finite_f32(*value, "action float value")
            }
            Self::Wait { seconds } => {
                validate_finite_f32(*seconds, "wait seconds")?;
                if *seconds < 0.0 {
                    return Err(AiError::InvalidParameter(
                        "wait seconds must be >= 0".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::MoveToward {
                position_key,
                target_key,
                speed,
                arrive_radius,
            } => {
                validate_key(position_key)?;
                validate_key(target_key)?;
                validate_finite_f32(*speed, "move_toward speed")?;
                validate_finite_f32(*arrive_radius, "move_toward arrive_radius")?;
                if *speed < 0.0 {
                    return Err(AiError::InvalidParameter(
                        "move_toward speed must be >= 0".to_owned(),
                    ));
                }
                if *arrive_radius < 0.0 {
                    return Err(AiError::InvalidParameter(
                        "move_toward arrive_radius must be >= 0".to_owned(),
                    ));
                }
                Ok(())
            }
        }
    }

    fn tick(
        &self,
        runtime: &mut ActionRuntime,
        bb: &mut Blackboard,
        dt: f32,
    ) -> Result<BtStatus, AiError> {
        match self {
            Self::SetBool { key, value } => {
                bb.set(key.clone(), AiValue::Bool(*value))?;
                Ok(BtStatus::Success)
            }
            Self::SetInt { key, value } => {
                bb.set(key.clone(), AiValue::Int(*value))?;
                Ok(BtStatus::Success)
            }
            Self::SetFloat { key, value } => {
                bb.set(key.clone(), AiValue::Float(*value))?;
                Ok(BtStatus::Success)
            }
            Self::ClearKey { key } => {
                bb.remove(key);
                Ok(BtStatus::Success)
            }
            Self::Wait { seconds } => {
                runtime.elapsed += dt;
                if !runtime.elapsed.is_finite() {
                    runtime.elapsed = f32::INFINITY;
                }
                if runtime.elapsed >= *seconds {
                    runtime.elapsed = 0.0;
                    Ok(BtStatus::Success)
                } else {
                    Ok(BtStatus::Running)
                }
            }
            Self::MoveToward {
                position_key,
                target_key,
                speed,
                arrive_radius,
            } => {
                let pos = bb.get_vec2(position_key)?;
                let target = bb.get_vec2(target_key)?;
                let dx = target[0] - pos[0];
                let dy = target[1] - pos[1];
                let dist_sq = dx * dx + dy * dy;
                if !dist_sq.is_finite() {
                    return Err(AiError::InvalidParameter(
                        "move_toward produced non-finite distance".to_owned(),
                    ));
                }
                let dist = dist_sq.sqrt();
                if dist <= *arrive_radius {
                    return Ok(BtStatus::Success);
                }
                if *speed == 0.0 || dt == 0.0 {
                    return Ok(BtStatus::Running);
                }
                let step = (*speed * dt).min(dist);
                if !step.is_finite() {
                    return Err(AiError::InvalidParameter(
                        "move_toward produced non-finite step".to_owned(),
                    ));
                }
                let nx = pos[0] + dx / dist * step;
                let ny = pos[1] + dy / dist * step;
                if !nx.is_finite() || !ny.is_finite() {
                    return Err(AiError::InvalidParameter(
                        "move_toward produced non-finite position".to_owned(),
                    ));
                }
                bb.set(position_key.clone(), AiValue::Vec2([nx, ny]))?;
                let ndx = target[0] - nx;
                let ndy = target[1] - ny;
                let ndist = (ndx * ndx + ndy * ndy).sqrt();
                if ndist <= *arrive_radius {
                    Ok(BtStatus::Success)
                } else {
                    Ok(BtStatus::Running)
                }
            }
        }
    }
}

/// Behavior tree node.
///
/// Composite nodes keep runtime cursor/state:
/// - `Sequence`/`Selector` resume from the current child while `Running` and reset on completion.
/// - `Repeat` consumes one iteration per child `Success`.
/// - `Cooldown` blocks child execution for `seconds` after a successful child tick.
#[derive(Clone, Debug, PartialEq)]
pub enum BtNode {
    Sequence {
        children: Vec<BtNode>,
        current: usize,
    },
    Selector {
        children: Vec<BtNode>,
        current: usize,
    },
    Invert {
        child: Box<BtNode>,
    },
    Succeed {
        child: Box<BtNode>,
    },
    Fail {
        child: Box<BtNode>,
    },
    Repeat {
        child: Box<BtNode>,
        count: u32,
        remaining: u32,
    },
    Cooldown {
        child: Box<BtNode>,
        seconds: f32,
        elapsed_since_success: f32,
        ready: bool,
    },
    Condition {
        condition: CompareCondition,
    },
    Action {
        action: Action,
        runtime: ActionRuntime,
    },
    /// Follows a 2D path stored in the blackboard (`AiValue::Path`).
    ///
    /// Runtime state: `waypoint_index` is the current target waypoint and is
    /// reset to 0 on [`Self::reset`]. On `Success` the index is reset to 0 and
    /// the path value is kept in the blackboard (the caller decides when to
    /// replace/clear it). Missing/invalid keys or type mismatches return typed
    /// [`AiError`]s, consistent with other nodes. An empty path returns
    /// `Failure`.
    FollowPath {
        path_key: String,
        position_key: String,
        velocity_key: String,
        max_speed: f32,
        arrival_radius: f32,
        waypoint_radius: f32,
        waypoint_index: usize,
    },
    /// Selects a utility action from [`UtilityBrain`] and writes the selected
    /// action index and optional score to the blackboard.
    ///
    /// Writes `selected_action_key` as `AiValue::Int(action_index)` and, when
    /// configured, `selected_score_key` as `AiValue::Float(score)`.
    /// Returns `Success` on selection. Runtime key/type errors return typed
    /// [`AiError`]. Defensive empty-brain selection uses `fallback`.
    UtilitySelect {
        brain: UtilityBrain,
        selected_action_key: String,
        selected_score_key: Option<String>,
        fallback: UtilitySelectFallback,
    },
    /// Perceives stimuli from blackboard and writes perception result.
    ///
    /// Reads observer position/facing (`Vec2`) and stimuli (`Stimuli`) from the
    /// blackboard, evaluates range/FOV using [`Perception`] (no nav-grid LOS),
    /// then writes `output_count_key` as `AiValue::Int(visible_count)`.
    /// When a visible target exists, optionally writes closest target id/position.
    /// Returns `Success` when at least one target is visible, otherwise `Failure`.
    PerceiveAny {
        config: PerceptionConfig,
        observer_position_key: String,
        observer_facing_key: String,
        stimuli_key: String,
        output_count_key: String,
        output_target_id_key: Option<String>,
        output_target_position_key: Option<String>,
    },
}

impl BtNode {
    /// Creates a sequence node.
    #[must_use]
    pub fn sequence(children: Vec<BtNode>) -> Self {
        Self::Sequence {
            children,
            current: 0,
        }
    }

    /// Creates a selector node.
    #[must_use]
    pub fn selector(children: Vec<BtNode>) -> Self {
        Self::Selector {
            children,
            current: 0,
        }
    }

    /// Creates an inverter decorator.
    #[must_use]
    pub fn invert(child: BtNode) -> Self {
        Self::Invert {
            child: Box::new(child),
        }
    }

    /// Creates a decorator that converts completion to Success.
    #[must_use]
    pub fn succeed(child: BtNode) -> Self {
        Self::Succeed {
            child: Box::new(child),
        }
    }

    /// Creates a decorator that converts completion to Failure.
    #[must_use]
    pub fn fail(child: BtNode) -> Self {
        Self::Fail {
            child: Box::new(child),
        }
    }

    /// Creates a repeat decorator. `count` must be > 0.
    #[must_use]
    pub fn repeat(child: BtNode, count: u32) -> Self {
        Self::Repeat {
            child: Box::new(child),
            count,
            remaining: count,
        }
    }

    /// Creates a cooldown decorator. `seconds` must be finite and >= 0.
    #[must_use]
    pub fn cooldown(child: BtNode, seconds: f32) -> Self {
        Self::Cooldown {
            child: Box::new(child),
            seconds,
            elapsed_since_success: 0.0,
            ready: true,
        }
    }

    /// Creates a condition leaf.
    #[must_use]
    pub fn condition(condition: CompareCondition) -> Self {
        Self::Condition { condition }
    }

    /// Creates an action leaf.
    #[must_use]
    pub fn action(action: Action) -> Self {
        Self::Action {
            action,
            runtime: ActionRuntime::default(),
        }
    }

    /// Creates a `FollowPath` action node.
    ///
    /// The path is read from `path_key` (`AiValue::Path`), position from
    /// `position_key` (`AiValue::Vec2`), and velocity is written to
    /// `velocity_key` (`AiValue::Vec2`).
    #[must_use]
    pub fn follow_path_action(
        path_key: impl Into<String>,
        position_key: impl Into<String>,
        velocity_key: impl Into<String>,
        max_speed: f32,
        arrival_radius: f32,
        waypoint_radius: f32,
    ) -> Self {
        Self::FollowPath {
            path_key: path_key.into(),
            position_key: position_key.into(),
            velocity_key: velocity_key.into(),
            max_speed,
            arrival_radius,
            waypoint_radius,
            waypoint_index: 0,
        }
    }

    /// Creates a utility-selection leaf node.
    #[must_use]
    pub fn utility_select(
        brain: UtilityBrain,
        selected_action_key: impl Into<String>,
        selected_score_key: Option<String>,
        fallback: UtilitySelectFallback,
    ) -> Self {
        Self::UtilitySelect {
            brain,
            selected_action_key: selected_action_key.into(),
            selected_score_key,
            fallback,
        }
    }

    /// Creates a perception leaf node that reads observer/stimuli from blackboard.
    #[must_use]
    pub fn perceive_any(
        config: PerceptionConfig,
        observer_position_key: impl Into<String>,
        observer_facing_key: impl Into<String>,
        stimuli_key: impl Into<String>,
        output_count_key: impl Into<String>,
        output_target_id_key: Option<String>,
        output_target_position_key: Option<String>,
    ) -> Self {
        Self::PerceiveAny {
            config,
            observer_position_key: observer_position_key.into(),
            observer_facing_key: observer_facing_key.into(),
            stimuli_key: stimuli_key.into(),
            output_count_key: output_count_key.into(),
            output_target_id_key,
            output_target_position_key,
        }
    }

    /// Resets runtime state recursively.
    pub fn reset(&mut self) {
        match self {
            Self::Sequence { children, current } | Self::Selector { children, current } => {
                *current = 0;
                for child in children {
                    child.reset();
                }
            }
            Self::Invert { child } | Self::Succeed { child } | Self::Fail { child } => {
                child.reset();
            }
            Self::Repeat {
                child,
                count,
                remaining,
            } => {
                *remaining = *count;
                child.reset();
            }
            Self::Cooldown {
                child,
                elapsed_since_success,
                ready,
                ..
            } => {
                *elapsed_since_success = 0.0;
                *ready = true;
                child.reset();
            }
            Self::Action { runtime, .. } => runtime.reset(),
            Self::FollowPath { waypoint_index, .. } => {
                *waypoint_index = 0;
            }
            Self::Condition { .. } | Self::UtilitySelect { .. } | Self::PerceiveAny { .. } => {}
        }
    }

    fn validate(&self, depth: usize) -> Result<usize, AiError> {
        if depth > MAX_BT_DEPTH {
            return Err(AiError::TooDeep {
                depth,
                limit: MAX_BT_DEPTH,
            });
        }
        let mut count: usize = 1;
        match self {
            Self::Sequence { children, .. } | Self::Selector { children, .. } => {
                Self::validate_composite(children, depth, &mut count)?;
            }
            Self::Invert { child } | Self::Succeed { child } | Self::Fail { child } => {
                count = count.saturating_add(child.validate(depth + 1)?);
            }
            Self::Repeat {
                child,
                count: repeat_count,
                ..
            } => {
                if *repeat_count == 0 {
                    return Err(AiError::InvalidTree(
                        "repeat count must be greater than zero".to_owned(),
                    ));
                }
                count = count.saturating_add(child.validate(depth + 1)?);
            }
            Self::Cooldown { child, seconds, .. } => {
                validate_finite_f32(*seconds, "cooldown seconds")?;
                if *seconds < 0.0 {
                    return Err(AiError::InvalidTree(
                        "cooldown seconds must be >= 0".to_owned(),
                    ));
                }
                count = count.saturating_add(child.validate(depth + 1)?);
            }
            Self::Condition { condition } => condition.validate()?,
            Self::Action { action, .. } => action.validate()?,
            Self::FollowPath {
                path_key,
                position_key,
                velocity_key,
                max_speed,
                arrival_radius,
                waypoint_radius,
                ..
            } => Self::validate_follow_path(
                path_key,
                position_key,
                velocity_key,
                *max_speed,
                *arrival_radius,
                *waypoint_radius,
            )?,
            Self::UtilitySelect {
                brain,
                selected_action_key,
                selected_score_key,
                ..
            } => Self::validate_utility_select(
                brain,
                selected_action_key,
                selected_score_key.as_ref(),
            )?,
            Self::PerceiveAny {
                config,
                observer_position_key,
                observer_facing_key,
                stimuli_key,
                output_count_key,
                output_target_id_key,
                output_target_position_key,
            } => Self::validate_perceive_any(
                config,
                observer_position_key,
                observer_facing_key,
                stimuli_key,
                output_count_key,
                output_target_id_key.as_deref(),
                output_target_position_key.as_deref(),
            )?,
        }
        if count > MAX_BT_NODES {
            return Err(AiError::TooManyNodes {
                count,
                limit: MAX_BT_NODES,
            });
        }
        Ok(count)
    }

    fn validate_composite(
        children: &[Self],
        depth: usize,
        count: &mut usize,
    ) -> Result<(), AiError> {
        if children.is_empty() {
            return Err(AiError::InvalidTree(
                "composite node must have at least one child".to_owned(),
            ));
        }
        if children.len() > MAX_BT_CHILDREN {
            return Err(AiError::InvalidTree(format!(
                "composite node child count {} exceeds MAX_BT_CHILDREN {}",
                children.len(),
                MAX_BT_CHILDREN
            )));
        }
        for child in children {
            *count = count.saturating_add(child.validate(depth + 1)?);
            if *count > MAX_BT_NODES {
                return Err(AiError::TooManyNodes {
                    count: *count,
                    limit: MAX_BT_NODES,
                });
            }
        }
        Ok(())
    }

    fn validate_follow_path(
        path_key: &str,
        position_key: &str,
        velocity_key: &str,
        max_speed: f32,
        arrival_radius: f32,
        waypoint_radius: f32,
    ) -> Result<(), AiError> {
        validate_key(path_key)?;
        validate_key(position_key)?;
        validate_key(velocity_key)?;
        validate_finite_f32(max_speed, "follow_path.max_speed")?;
        if max_speed <= 0.0 {
            return Err(AiError::InvalidTree(
                "follow_path.max_speed must be > 0".to_owned(),
            ));
        }
        validate_finite_f32(arrival_radius, "follow_path.arrival_radius")?;
        if arrival_radius < 0.0 {
            return Err(AiError::InvalidTree(
                "follow_path.arrival_radius must be >= 0".to_owned(),
            ));
        }
        validate_finite_f32(waypoint_radius, "follow_path.waypoint_radius")?;
        if waypoint_radius <= 0.0 {
            return Err(AiError::InvalidTree(
                "follow_path.waypoint_radius must be > 0".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_utility_select(
        brain: &UtilityBrain,
        selected_action_key: &str,
        selected_score_key: Option<&String>,
    ) -> Result<(), AiError> {
        brain.validate()?;
        validate_key(selected_action_key)?;
        if let Some(score_key) = selected_score_key {
            validate_key(score_key)?;
            if score_key == selected_action_key {
                return Err(AiError::InvalidTree(
                    "utility_select selected_score_key must differ from selected_action_key"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    fn validate_perceive_any(
        config: &PerceptionConfig,
        observer_position_key: &str,
        observer_facing_key: &str,
        stimuli_key: &str,
        output_count_key: &str,
        output_target_id_key: Option<&str>,
        output_target_position_key: Option<&str>,
    ) -> Result<(), AiError> {
        config.validate()?;
        validate_key(observer_position_key)?;
        validate_key(observer_facing_key)?;
        validate_key(stimuli_key)?;
        validate_key(output_count_key)?;

        let mut keys: Vec<&str> = Vec::with_capacity(7);
        keys.push(observer_position_key);
        keys.push(observer_facing_key);
        keys.push(stimuli_key);
        keys.push(output_count_key);
        if let Some(id_key) = output_target_id_key {
            validate_key(id_key)?;
            keys.push(id_key);
        }
        if let Some(pos_key) = output_target_position_key {
            validate_key(pos_key)?;
            keys.push(pos_key);
        }
        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                if keys[i] == keys[j] {
                    return Err(AiError::InvalidTree(
                        "perceive_any keys must be unique".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn tick(&mut self, bb: &mut Blackboard, dt: f32) -> Result<BtStatus, AiError> {
        match self {
            Self::Sequence { children, current } => tick_sequence(children, current, bb, dt),
            Self::Selector { children, current } => tick_selector(children, current, bb, dt),
            Self::Invert { child } => tick_invert(child, bb, dt),
            Self::Succeed { child } => tick_succeed(child, bb, dt),
            Self::Fail { child } => tick_fail(child, bb, dt),
            Self::Repeat {
                child,
                count,
                remaining,
            } => tick_repeat(child, *count, remaining, bb, dt),
            Self::Cooldown {
                child,
                seconds,
                elapsed_since_success,
                ready,
            } => tick_cooldown(child, *seconds, elapsed_since_success, ready, bb, dt),
            Self::Condition { condition } => {
                if condition.evaluate(bb)? {
                    Ok(BtStatus::Success)
                } else {
                    Ok(BtStatus::Failure)
                }
            }
            Self::Action { action, runtime } => action.tick(runtime, bb, dt),
            Self::FollowPath {
                path_key,
                position_key,
                velocity_key,
                max_speed,
                arrival_radius,
                waypoint_radius,
                waypoint_index,
            } => tick_follow_path(
                FollowPathTick {
                    path_key,
                    position_key,
                    velocity_key,
                    max_speed: *max_speed,
                    arrival_radius: *arrival_radius,
                    waypoint_radius: *waypoint_radius,
                    waypoint_index,
                    dt,
                },
                bb,
            ),
            Self::UtilitySelect {
                brain,
                selected_action_key,
                selected_score_key,
                fallback,
            } => tick_utility_select(
                brain,
                selected_action_key,
                selected_score_key.as_deref(),
                *fallback,
                bb,
            ),
            Self::PerceiveAny {
                config,
                observer_position_key,
                observer_facing_key,
                stimuli_key,
                output_count_key,
                output_target_id_key,
                output_target_position_key,
            } => tick_perceive_any(
                PerceiveAnyTick {
                    config: *config,
                    observer_position_key,
                    observer_facing_key,
                    stimuli_key,
                    output_count_key,
                    output_target_id_key: output_target_id_key.as_deref(),
                    output_target_position_key: output_target_position_key.as_deref(),
                },
                bb,
            ),
        }
    }
}

fn reset_children(children: &mut [BtNode]) {
    for child in children {
        child.reset();
    }
}

fn tick_sequence(
    children: &mut [BtNode],
    current: &mut usize,
    bb: &mut Blackboard,
    dt: f32,
) -> Result<BtStatus, AiError> {
    while *current < children.len() {
        match children[*current].tick(bb, dt)? {
            BtStatus::Success => {
                *current += 1;
            }
            BtStatus::Running => return Ok(BtStatus::Running),
            BtStatus::Failure => {
                reset_children(children);
                *current = 0;
                return Ok(BtStatus::Failure);
            }
        }
    }
    reset_children(children);
    *current = 0;
    Ok(BtStatus::Success)
}

fn tick_selector(
    children: &mut [BtNode],
    current: &mut usize,
    bb: &mut Blackboard,
    dt: f32,
) -> Result<BtStatus, AiError> {
    while *current < children.len() {
        match children[*current].tick(bb, dt)? {
            BtStatus::Success => {
                reset_children(children);
                *current = 0;
                return Ok(BtStatus::Success);
            }
            BtStatus::Running => return Ok(BtStatus::Running),
            BtStatus::Failure => {
                *current += 1;
            }
        }
    }
    reset_children(children);
    *current = 0;
    Ok(BtStatus::Failure)
}

fn tick_invert(child: &mut BtNode, bb: &mut Blackboard, dt: f32) -> Result<BtStatus, AiError> {
    match child.tick(bb, dt)? {
        BtStatus::Success => {
            child.reset();
            Ok(BtStatus::Failure)
        }
        BtStatus::Failure => {
            child.reset();
            Ok(BtStatus::Success)
        }
        BtStatus::Running => Ok(BtStatus::Running),
    }
}

fn tick_succeed(child: &mut BtNode, bb: &mut Blackboard, dt: f32) -> Result<BtStatus, AiError> {
    match child.tick(bb, dt)? {
        BtStatus::Running => Ok(BtStatus::Running),
        BtStatus::Success | BtStatus::Failure => {
            child.reset();
            Ok(BtStatus::Success)
        }
    }
}

fn tick_fail(child: &mut BtNode, bb: &mut Blackboard, dt: f32) -> Result<BtStatus, AiError> {
    match child.tick(bb, dt)? {
        BtStatus::Running => Ok(BtStatus::Running),
        BtStatus::Success | BtStatus::Failure => {
            child.reset();
            Ok(BtStatus::Failure)
        }
    }
}

fn tick_repeat(
    child: &mut BtNode,
    count: u32,
    remaining: &mut u32,
    bb: &mut Blackboard,
    dt: f32,
) -> Result<BtStatus, AiError> {
    if count == 0 {
        return Err(AiError::InvalidTree(
            "repeat count must be greater than zero".to_owned(),
        ));
    }
    if *remaining == 0 {
        *remaining = count;
    }
    loop {
        match child.tick(bb, dt)? {
            BtStatus::Running => return Ok(BtStatus::Running),
            BtStatus::Failure => {
                child.reset();
                *remaining = count;
                return Ok(BtStatus::Failure);
            }
            BtStatus::Success => {
                child.reset();
                *remaining = remaining.saturating_sub(1);
                if *remaining == 0 {
                    *remaining = count;
                    return Ok(BtStatus::Success);
                }
            }
        }
    }
}

fn tick_cooldown(
    child: &mut BtNode,
    seconds: f32,
    elapsed_since_success: &mut f32,
    ready: &mut bool,
    bb: &mut Blackboard,
    dt: f32,
) -> Result<BtStatus, AiError> {
    validate_finite_f32(seconds, "cooldown seconds")?;
    if seconds < 0.0 {
        return Err(AiError::InvalidTree(
            "cooldown seconds must be >= 0".to_owned(),
        ));
    }
    if !*ready {
        *elapsed_since_success += dt;
        if !elapsed_since_success.is_finite() {
            *elapsed_since_success = f32::INFINITY;
        }
        if *elapsed_since_success >= seconds {
            *ready = true;
            *elapsed_since_success = 0.0;
        } else {
            return Ok(BtStatus::Failure);
        }
    }
    match child.tick(bb, dt)? {
        BtStatus::Success => {
            child.reset();
            if seconds > 0.0 {
                *ready = false;
                *elapsed_since_success = 0.0;
            } else {
                *ready = true;
                *elapsed_since_success = 0.0;
            }
            Ok(BtStatus::Success)
        }
        BtStatus::Failure => {
            child.reset();
            Ok(BtStatus::Failure)
        }
        BtStatus::Running => Ok(BtStatus::Running),
    }
}

fn ensure_blackboard_can_set(bb: &Blackboard, key: &str) -> Result<(), AiError> {
    validate_key(key)?;
    if bb.contains(key) {
        return Ok(());
    }
    if bb.len() >= MAX_BLACKBOARD_KEYS {
        return Err(AiError::TooManyKeys {
            count: bb.len().saturating_add(1),
            limit: MAX_BLACKBOARD_KEYS,
        });
    }
    Ok(())
}

struct FollowPathTick<'a> {
    path_key: &'a str,
    position_key: &'a str,
    velocity_key: &'a str,
    max_speed: f32,
    arrival_radius: f32,
    waypoint_radius: f32,
    waypoint_index: &'a mut usize,
    dt: f32,
}

fn validate_follow_path_runtime(
    max_speed: f32,
    arrival_radius: f32,
    waypoint_radius: f32,
) -> Result<(), AiError> {
    validate_finite_f32(max_speed, "follow_path.max_speed")?;
    if max_speed <= 0.0 {
        return Err(AiError::InvalidParameter(
            "follow_path.max_speed must be > 0".to_owned(),
        ));
    }
    validate_finite_f32(arrival_radius, "follow_path.arrival_radius")?;
    if arrival_radius < 0.0 {
        return Err(AiError::InvalidParameter(
            "follow_path.arrival_radius must be >= 0".to_owned(),
        ));
    }
    validate_finite_f32(waypoint_radius, "follow_path.waypoint_radius")?;
    if waypoint_radius <= 0.0 {
        return Err(AiError::InvalidParameter(
            "follow_path.waypoint_radius must be > 0".to_owned(),
        ));
    }
    Ok(())
}

fn tick_follow_path(params: FollowPathTick<'_>, bb: &mut Blackboard) -> Result<BtStatus, AiError> {
    let FollowPathTick {
        path_key,
        position_key,
        velocity_key,
        max_speed,
        arrival_radius,
        waypoint_radius,
        waypoint_index,
        dt,
    } = params;
    validate_follow_path_runtime(max_speed, arrival_radius, waypoint_radius)?;

    let path = bb.get_path(path_key)?.to_vec();
    if path.len() > MAX_PATH_POINTS {
        return Err(AiError::LimitExceeded(format!(
            "follow_path path point count {} exceeds MAX_PATH_POINTS {}",
            path.len(),
            MAX_PATH_POINTS
        )));
    }
    if path.is_empty() {
        *waypoint_index = 0;
        ensure_blackboard_can_set(bb, velocity_key)?;
        bb.set(velocity_key.to_owned(), AiValue::Vec2([0.0, 0.0]))?;
        return Ok(BtStatus::Failure);
    }

    let position = bb.get_vec2(position_key)?;
    ensure_blackboard_can_set(bb, velocity_key)?;

    let last = *path
        .last()
        .ok_or_else(|| AiError::InvalidParameter("follow_path path is empty".to_owned()))?;
    let to_last = [last[0] - position[0], last[1] - position[1]];
    let last_dist_sq = to_last[0] * to_last[0] + to_last[1] * to_last[1];
    if !last_dist_sq.is_finite() {
        return Err(AiError::InvalidParameter(
            "follow_path produced non-finite distance".to_owned(),
        ));
    }
    if last_dist_sq <= arrival_radius * arrival_radius {
        *waypoint_index = 0;
        bb.set(position_key.to_owned(), AiValue::Vec2(position))?;
        bb.set(velocity_key.to_owned(), AiValue::Vec2([0.0, 0.0]))?;
        return Ok(BtStatus::Success);
    }

    let result = follow_path(
        position,
        &path,
        *waypoint_index,
        max_speed,
        dt,
        waypoint_radius,
    )?;
    let vx = if dt > 0.0 {
        (result.position[0] - position[0]) / dt
    } else {
        0.0
    };
    let vy = if dt > 0.0 {
        (result.position[1] - position[1]) / dt
    } else {
        0.0
    };
    if !vx.is_finite() || !vy.is_finite() {
        return Err(AiError::InvalidParameter(
            "follow_path produced non-finite velocity".to_owned(),
        ));
    }

    let final_point = *path
        .last()
        .ok_or_else(|| AiError::InvalidParameter("follow_path path is empty".to_owned()))?;
    let dx = final_point[0] - result.position[0];
    let dy = final_point[1] - result.position[1];
    let final_dist_sq = dx * dx + dy * dy;
    if !final_dist_sq.is_finite() {
        return Err(AiError::InvalidParameter(
            "follow_path produced non-finite distance".to_owned(),
        ));
    }
    let arrived = result.arrived
        || (result.waypoint_index + 1 >= path.len()
            && final_dist_sq <= arrival_radius * arrival_radius);

    if arrived {
        *waypoint_index = 0;
        bb.set(position_key.to_owned(), AiValue::Vec2(result.position))?;
        bb.set(velocity_key.to_owned(), AiValue::Vec2([0.0, 0.0]))?;
        return Ok(BtStatus::Success);
    }

    *waypoint_index = result.waypoint_index;
    bb.set(position_key.to_owned(), AiValue::Vec2(result.position))?;
    bb.set(velocity_key.to_owned(), AiValue::Vec2([vx, vy]))?;
    Ok(BtStatus::Running)
}

fn utility_fallback_status(fallback: UtilitySelectFallback) -> BtStatus {
    match fallback {
        UtilitySelectFallback::Failure => BtStatus::Failure,
        UtilitySelectFallback::Success => BtStatus::Success,
    }
}

fn tick_utility_select(
    brain: &UtilityBrain,
    selected_action_key: &str,
    selected_score_key: Option<&str>,
    fallback: UtilitySelectFallback,
    bb: &mut Blackboard,
) -> Result<BtStatus, AiError> {
    brain.validate()?;
    validate_key(selected_action_key)?;
    if let Some(score_key) = selected_score_key {
        validate_key(score_key)?;
        if score_key == selected_action_key {
            return Err(AiError::InvalidParameter(
                "utility_select selected_score_key must differ from selected_action_key".to_owned(),
            ));
        }
    }

    let selected = match brain.select(bb) {
        Ok(score) => score,
        Err(AiError::InvalidParameter(msg))
            if msg == "utility brain must contain at least one action" =>
        {
            return Ok(utility_fallback_status(fallback));
        }
        Err(err) => return Err(err),
    };

    let selected_index = i64::try_from(selected.action_index).map_err(|_| {
        AiError::LimitExceeded(format!(
            "utility selected action index {} does not fit into i64",
            selected.action_index
        ))
    })?;
    validate_finite_f32(selected.score, "utility.selected_score")?;

    ensure_blackboard_can_set(bb, selected_action_key)?;
    if let Some(score_key) = selected_score_key {
        ensure_blackboard_can_set(bb, score_key)?;
    }

    bb.set(selected_action_key.to_owned(), AiValue::Int(selected_index))?;
    if let Some(score_key) = selected_score_key {
        bb.set(score_key.to_owned(), AiValue::Float(selected.score))?;
    }
    Ok(BtStatus::Success)
}

struct PerceiveAnyTick<'a> {
    config: PerceptionConfig,
    observer_position_key: &'a str,
    observer_facing_key: &'a str,
    stimuli_key: &'a str,
    output_count_key: &'a str,
    output_target_id_key: Option<&'a str>,
    output_target_position_key: Option<&'a str>,
}

fn tick_perceive_any(
    params: PerceiveAnyTick<'_>,
    bb: &mut Blackboard,
) -> Result<BtStatus, AiError> {
    let PerceiveAnyTick {
        config,
        observer_position_key,
        observer_facing_key,
        stimuli_key,
        output_count_key,
        output_target_id_key,
        output_target_position_key,
    } = params;
    config.validate()?;
    let observer = Observer {
        position: bb.get_vec2(observer_position_key)?,
        facing: bb.get_vec2(observer_facing_key)?,
    };
    let stimuli = bb.get_stimuli(stimuli_key)?;

    let perception = Perception::new(config)?;
    let visible = perception.sense(observer, stimuli)?;
    let visible_count = visible.len();
    let visible_count_i64 = i64::try_from(visible_count).map_err(|_| {
        AiError::LimitExceeded(format!(
            "perceive_any visible count {visible_count} does not fit into i64"
        ))
    })?;

    let first_target = visible.first().copied();
    let first_target_id = match first_target {
        Some(target) => Some(i64::try_from(target.id).map_err(|_| {
            AiError::LimitExceeded(format!(
                "perceive_any target id {} does not fit into i64",
                target.id
            ))
        })?),
        None => None,
    };

    ensure_blackboard_can_set(bb, output_count_key)?;
    if first_target.is_some() {
        if let Some(id_key) = output_target_id_key {
            ensure_blackboard_can_set(bb, id_key)?;
        }
        if let Some(pos_key) = output_target_position_key {
            ensure_blackboard_can_set(bb, pos_key)?;
        }
    }

    bb.set(output_count_key.to_owned(), AiValue::Int(visible_count_i64))?;
    if let Some(target) = first_target {
        if let Some(id_key) = output_target_id_key {
            let id_value = first_target_id.ok_or_else(|| {
                AiError::InvalidParameter("perceive_any target id conversion missing".to_owned())
            })?;
            bb.set(id_key.to_owned(), AiValue::Int(id_value))?;
        }
        if let Some(pos_key) = output_target_position_key {
            bb.set(pos_key.to_owned(), AiValue::Vec2(target.position))?;
        }
    }

    if visible_count > 0 {
        Ok(BtStatus::Success)
    } else {
        Ok(BtStatus::Failure)
    }
}

/// Validated behavior tree wrapper.
#[derive(Clone, Debug, PartialEq)]
pub struct BehaviorTree {
    root: BtNode,
    node_count: usize,
}

impl BehaviorTree {
    /// Validates and creates a behavior tree.
    pub fn new(root: BtNode) -> Result<Self, AiError> {
        let node_count = root.validate(1)?;
        if node_count > MAX_BT_NODES {
            return Err(AiError::TooManyNodes {
                count: node_count,
                limit: MAX_BT_NODES,
            });
        }
        Ok(Self { root, node_count })
    }

    /// Returns the validated node count.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.node_count
    }

    /// Returns the root node.
    #[must_use]
    pub fn root(&self) -> &BtNode {
        &self.root
    }

    /// Returns the root node mutably.
    pub fn root_mut(&mut self) -> &mut BtNode {
        &mut self.root
    }

    /// Resets all runtime state.
    pub fn reset(&mut self) {
        self.root.reset();
    }

    /// Ticks the tree with a finite non-negative delta time in seconds.
    pub fn tick(&mut self, bb: &mut Blackboard, dt: f32) -> Result<BtStatus, AiError> {
        validate_finite_f32(dt, "dt")?;
        if dt < 0.0 {
            return Err(AiError::InvalidParameter("dt must be >= 0".to_owned()));
        }
        self.root.tick(bb, dt)
    }
}

/// Returns the squared length of a 2D vector.
#[must_use]
fn len_sq2(v: [f32; 2]) -> f32 {
    v[0] * v[0] + v[1] * v[1]
}

/// Returns the length of a 2D vector.
#[must_use]
fn len2(v: [f32; 2]) -> f32 {
    len_sq2(v).sqrt()
}

fn normalize2(v: [f32; 2]) -> Option<[f32; 2]> {
    let len = len2(v);
    if !len.is_finite() || len <= 1.0e-6 {
        None
    } else {
        Some([v[0] / len, v[1] / len])
    }
}

fn clamp_vec2_len(v: [f32; 2], max_len: f32) -> [f32; 2] {
    let len = len2(v);
    if !len.is_finite() || len <= max_len || len <= 1.0e-6 {
        if len.is_finite() && len <= max_len {
            return v;
        }
        if !len.is_finite() {
            return [0.0, 0.0];
        }
    }
    if len <= max_len {
        return v;
    }
    let scale = max_len / len;
    [v[0] * scale, v[1] * scale]
}

/// Computes a seek steering velocity toward `target`.
pub fn seek(current: [f32; 2], target: [f32; 2], max_speed: f32) -> Result<[f32; 2], AiError> {
    validate_finite_vec2(current, "seek.current")?;
    validate_finite_vec2(target, "seek.target")?;
    validate_finite_f32(max_speed, "seek.max_speed")?;
    if max_speed < 0.0 {
        return Err(AiError::InvalidParameter(
            "seek.max_speed must be >= 0".to_owned(),
        ));
    }
    let desired = [target[0] - current[0], target[1] - current[1]];
    Ok(match normalize2(desired) {
        Some(dir) => [dir[0] * max_speed, dir[1] * max_speed],
        None => [0.0, 0.0],
    })
}

/// Computes a flee steering velocity away from `target`.
pub fn flee(current: [f32; 2], target: [f32; 2], max_speed: f32) -> Result<[f32; 2], AiError> {
    validate_finite_vec2(current, "flee.current")?;
    validate_finite_vec2(target, "flee.target")?;
    validate_finite_f32(max_speed, "flee.max_speed")?;
    if max_speed < 0.0 {
        return Err(AiError::InvalidParameter(
            "flee.max_speed must be >= 0".to_owned(),
        ));
    }
    let desired = [current[0] - target[0], current[1] - target[1]];
    Ok(match normalize2(desired) {
        Some(dir) => [dir[0] * max_speed, dir[1] * max_speed],
        None => [0.0, 0.0],
    })
}

/// Computes an arrive steering velocity that slows down inside `slow_radius`.
pub fn arrive(
    current: [f32; 2],
    target: [f32; 2],
    max_speed: f32,
    slow_radius: f32,
) -> Result<[f32; 2], AiError> {
    validate_finite_vec2(current, "arrive.current")?;
    validate_finite_vec2(target, "arrive.target")?;
    validate_finite_f32(max_speed, "arrive.max_speed")?;
    validate_finite_f32(slow_radius, "arrive.slow_radius")?;
    if max_speed < 0.0 {
        return Err(AiError::InvalidParameter(
            "arrive.max_speed must be >= 0".to_owned(),
        ));
    }
    if slow_radius <= 0.0 {
        return Err(AiError::InvalidParameter(
            "arrive.slow_radius must be > 0".to_owned(),
        ));
    }
    let offset = [target[0] - current[0], target[1] - current[1]];
    let dist = len2(offset);
    if !dist.is_finite() {
        return Err(AiError::InvalidParameter(
            "arrive distance is not finite".to_owned(),
        ));
    }
    if dist <= 1.0e-6 {
        return Ok([0.0, 0.0]);
    }
    let speed = if dist < slow_radius {
        max_speed * (dist / slow_radius)
    } else {
        max_speed
    };
    let scale = speed / dist;
    let out = [offset[0] * scale, offset[1] * scale];
    if !out[0].is_finite() || !out[1].is_finite() {
        return Err(AiError::InvalidParameter(
            "arrive produced non-finite velocity".to_owned(),
        ));
    }
    Ok(out)
}

/// Integrates velocity and position with acceleration and speed clamping.
pub fn integrate(
    position: [f32; 2],
    velocity: [f32; 2],
    acceleration: [f32; 2],
    max_speed: f32,
    dt: f32,
) -> Result<([f32; 2], [f32; 2]), AiError> {
    validate_finite_vec2(position, "integrate.position")?;
    validate_finite_vec2(velocity, "integrate.velocity")?;
    validate_finite_vec2(acceleration, "integrate.acceleration")?;
    validate_finite_f32(max_speed, "integrate.max_speed")?;
    validate_finite_f32(dt, "integrate.dt")?;
    if max_speed < 0.0 {
        return Err(AiError::InvalidParameter(
            "integrate.max_speed must be >= 0".to_owned(),
        ));
    }
    if dt < 0.0 {
        return Err(AiError::InvalidParameter(
            "integrate.dt must be >= 0".to_owned(),
        ));
    }
    let mut next_vel = [
        velocity[0] + acceleration[0] * dt,
        velocity[1] + acceleration[1] * dt,
    ];
    if !next_vel[0].is_finite() || !next_vel[1].is_finite() {
        return Err(AiError::InvalidParameter(
            "integrate produced non-finite velocity".to_owned(),
        ));
    }
    next_vel = clamp_vec2_len(next_vel, max_speed);
    let next_pos = [
        position[0] + next_vel[0] * dt,
        position[1] + next_vel[1] * dt,
    ];
    if !next_pos[0].is_finite() || !next_pos[1].is_finite() {
        return Err(AiError::InvalidParameter(
            "integrate produced non-finite position".to_owned(),
        ));
    }
    Ok((next_pos, next_vel))
}

/// A simple deterministic wandering steering agent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SteeringAgent {
    state: u32,
}

impl SteeringAgent {
    /// Creates a wander agent with a deterministic non-zero seed.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x6D2B_79F5 } else { seed },
        }
    }

    /// Returns the current internal RNG state.
    #[must_use]
    pub fn state(&self) -> u32 {
        self.state
    }

    fn next_u32(&mut self) -> u32 {
        // Xorshift32 (deterministic, no external deps).
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        if x == 0 {
            x = 0x6D2B_79F5;
        }
        self.state = x;
        x
    }

    /// Returns a deterministic wander direction scaled by `max_speed`.
    pub fn wander(&mut self, max_speed: f32) -> Result<[f32; 2], AiError> {
        validate_finite_f32(max_speed, "wander.max_speed")?;
        if max_speed < 0.0 {
            return Err(AiError::InvalidParameter(
                "wander.max_speed must be >= 0".to_owned(),
            ));
        }
        let a = self.next_u32();
        let b = self.next_u32();
        // Map to [-1, 1].
        let x = (a as f32 / u32::MAX as f32) * 2.0 - 1.0;
        let y = (b as f32 / u32::MAX as f32) * 2.0 - 1.0;
        let v = [x, y];
        Ok(match normalize2(v) {
            Some(dir) => [dir[0] * max_speed, dir[1] * max_speed],
            None => [max_speed, 0.0],
        })
    }
}

/// Computes a separation velocity away from nearby neighbors.
pub fn separation(
    current: [f32; 2],
    neighbors: &[[f32; 2]],
    desired_distance: f32,
) -> Result<[f32; 2], AiError> {
    validate_finite_vec2(current, "separation.current")?;
    validate_finite_f32(desired_distance, "separation.desired_distance")?;
    if desired_distance < 0.0 {
        return Err(AiError::InvalidParameter(
            "separation.desired_distance must be >= 0".to_owned(),
        ));
    }
    let mut out = [0.0_f32, 0.0_f32];
    let mut count: u32 = 0;
    for (idx, n) in neighbors.iter().enumerate() {
        validate_finite_vec2(*n, "separation.neighbor")?;
        let dx = current[0] - n[0];
        let dy = current[1] - n[1];
        let dist = (dx * dx + dy * dy).sqrt();
        if !dist.is_finite() {
            return Err(AiError::InvalidParameter(format!(
                "separation neighbor {idx} produced non-finite distance"
            )));
        }
        if dist > 0.0 && dist < desired_distance {
            let scale = (desired_distance - dist) / dist;
            out[0] += dx * scale;
            out[1] += dy * scale;
            count += 1;
        }
    }
    if count > 0 {
        let inv = 1.0 / count as f32;
        out[0] *= inv;
        out[1] *= inv;
    }
    if !out[0].is_finite() || !out[1].is_finite() {
        return Err(AiError::InvalidParameter(
            "separation produced non-finite velocity".to_owned(),
        ));
    }
    Ok(out)
}

/// A simple avoidance force that pushes away from an obstacle when inside `radius`.
pub fn avoidance(
    current: [f32; 2],
    velocity: [f32; 2],
    obstacle: [f32; 2],
    radius: f32,
) -> Result<[f32; 2], AiError> {
    validate_finite_vec2(current, "avoidance.current")?;
    validate_finite_vec2(velocity, "avoidance.velocity")?;
    validate_finite_vec2(obstacle, "avoidance.obstacle")?;
    validate_finite_f32(radius, "avoidance.radius")?;
    if radius <= 0.0 {
        return Err(AiError::InvalidParameter(
            "avoidance.radius must be > 0".to_owned(),
        ));
    }
    let to_obstacle = [obstacle[0] - current[0], obstacle[1] - current[1]];
    let dist = len2(to_obstacle);
    if !dist.is_finite() {
        return Err(AiError::InvalidParameter(
            "avoidance distance is not finite".to_owned(),
        ));
    }
    if dist >= radius || dist <= 1.0e-6 {
        return Ok([0.0, 0.0]);
    }
    // Only avoid when moving roughly toward the obstacle.
    let speed = len2(velocity);
    if speed > 1.0e-6 {
        let vel_dir = [velocity[0] / speed, velocity[1] / speed];
        let obs_dir = [to_obstacle[0] / dist, to_obstacle[1] / dist];
        let dot = vel_dir[0] * obs_dir[0] + vel_dir[1] * obs_dir[1];
        if dot <= 0.0 {
            return Ok([0.0, 0.0]);
        }
    }
    let strength = (radius - dist) / radius;
    let away = [-to_obstacle[0] / dist, -to_obstacle[1] / dist];
    let out = [
        away[0] * strength * speed.max(1.0),
        away[1] * strength * speed.max(1.0),
    ];
    if !out[0].is_finite() || !out[1].is_finite() {
        return Err(AiError::InvalidParameter(
            "avoidance produced non-finite velocity".to_owned(),
        ));
    }
    Ok(out)
}

/// Result of [`follow_path`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollowPathResult {
    /// Updated position.
    pub position: [f32; 2],
    /// Current waypoint index after advancement.
    pub waypoint_index: usize,
    /// `true` when the final waypoint has been reached.
    pub arrived: bool,
}

fn validate_follow_path_args(
    position: [f32; 2],
    path: &[[f32; 2]],
    speed: f32,
    dt: f32,
    waypoint_radius: f32,
) -> Result<(), AiError> {
    validate_finite_vec2(position, "follow_path.position")?;
    validate_finite_f32(speed, "follow_path.speed")?;
    validate_finite_f32(dt, "follow_path.dt")?;
    validate_finite_f32(waypoint_radius, "follow_path.waypoint_radius")?;
    if speed < 0.0 {
        return Err(AiError::InvalidParameter(
            "follow_path.speed must be >= 0".to_owned(),
        ));
    }
    if dt < 0.0 {
        return Err(AiError::InvalidParameter(
            "follow_path.dt must be >= 0".to_owned(),
        ));
    }
    if waypoint_radius < 0.0 {
        return Err(AiError::InvalidParameter(
            "follow_path.waypoint_radius must be >= 0".to_owned(),
        ));
    }
    if path.len() > MAX_FOLLOW_PATH_WAYPOINTS {
        return Err(AiError::LimitExceeded(format!(
            "follow_path waypoint count {} exceeds MAX_FOLLOW_PATH_WAYPOINTS {}",
            path.len(),
            MAX_FOLLOW_PATH_WAYPOINTS
        )));
    }
    for point in path {
        validate_finite_vec2(*point, "follow_path.waypoint")?;
    }
    Ok(())
}

/// Advances a position along a 2D waypoint path using simple steering.
///
/// Waypoints are consumed in order when within `waypoint_radius`. The final
/// waypoint is considered arrived when reached within `waypoint_radius`.
pub fn follow_path(
    position: [f32; 2],
    path: &[[f32; 2]],
    waypoint_index: usize,
    speed: f32,
    dt: f32,
    waypoint_radius: f32,
) -> Result<FollowPathResult, AiError> {
    validate_follow_path_args(position, path, speed, dt, waypoint_radius)?;
    if path.is_empty() {
        return Ok(FollowPathResult {
            position,
            waypoint_index: 0,
            arrived: true,
        });
    }
    let mut idx = waypoint_index.min(path.len().saturating_sub(1));
    let mut pos = position;
    let mut remaining = speed * dt;
    if !remaining.is_finite() {
        return Err(AiError::InvalidParameter(
            "follow_path step is not finite".to_owned(),
        ));
    }
    let max_steps = path.len().saturating_add(1);
    let mut steps: usize = 0;
    loop {
        let target = path[idx];
        let dx = target[0] - pos[0];
        let dy = target[1] - pos[1];
        let dist = (dx * dx + dy * dy).sqrt();
        if !dist.is_finite() {
            return Err(AiError::InvalidParameter(
                "follow_path distance is not finite".to_owned(),
            ));
        }
        if dist <= waypoint_radius {
            if idx + 1 >= path.len() {
                return Ok(FollowPathResult {
                    position: pos,
                    waypoint_index: idx,
                    arrived: true,
                });
            }
            idx += 1;
            steps += 1;
            if steps > max_steps {
                return Err(AiError::LimitExceeded(
                    "follow_path exceeded waypoint advancement bound".to_owned(),
                ));
            }
            continue;
        }
        if remaining <= 0.0 {
            return Ok(FollowPathResult {
                position: pos,
                waypoint_index: idx,
                arrived: false,
            });
        }
        let step = remaining.min(dist);
        let nx = pos[0] + dx / dist * step;
        let ny = pos[1] + dy / dist * step;
        if !nx.is_finite() || !ny.is_finite() {
            return Err(AiError::InvalidParameter(
                "follow_path produced non-finite position".to_owned(),
            ));
        }
        pos = [nx, ny];
        remaining -= step;
        let ndx = target[0] - pos[0];
        let ndy = target[1] - pos[1];
        let ndist = (ndx * ndx + ndy * ndy).sqrt();
        if ndist <= waypoint_radius {
            if idx + 1 >= path.len() {
                return Ok(FollowPathResult {
                    position: pos,
                    waypoint_index: idx,
                    arrived: true,
                });
            }
            idx += 1;
            steps += 1;
            if steps > max_steps {
                return Err(AiError::LimitExceeded(
                    "follow_path exceeded waypoint advancement bound".to_owned(),
                ));
            }
            // keep remaining budget for next waypoint
            continue;
        }
        return Ok(FollowPathResult {
            position: pos,
            waypoint_index: idx,
            arrived: false,
        });
    }
}

/// Convenience: converts [`NavPoint`] path to `[f32;2]` waypoints and follows it.
pub fn follow_nav_points(
    position: [f32; 2],
    path: &[NavPoint],
    waypoint_index: usize,
    speed: f32,
    dt: f32,
    waypoint_radius: f32,
) -> Result<FollowPathResult, AiError> {
    if path.len() > MAX_FOLLOW_PATH_WAYPOINTS {
        return Err(AiError::LimitExceeded(format!(
            "follow_nav_points waypoint count {} exceeds MAX_FOLLOW_PATH_WAYPOINTS {}",
            path.len(),
            MAX_FOLLOW_PATH_WAYPOINTS
        )));
    }
    let mut points: Vec<[f32; 2]> = Vec::with_capacity(path.len());
    for p in path {
        points.push([p.x, p.y]);
    }
    follow_path(
        position,
        &points,
        waypoint_index,
        speed,
        dt,
        waypoint_radius,
    )
}

/// Maximum number of stimuli processed by perception in one sense call.
pub const MAX_PERCEPTION_STIMULI: usize = 65_536;
/// Maximum number of perceived targets returned/stored.
pub const MAX_PERCEIVED_TARGETS: usize = 65_536;
/// Maximum number of memory entries in [`PerceptionMemory`].
pub const MAX_PERCEPTION_MEMORY: usize = 65_536;

/// A world stimulus that can be perceived by an agent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stimulus {
    /// Stable stimulus identifier (used for deterministic tie-breaking/memory).
    pub id: u64,
    /// Optional compact kind/tag.
    pub kind: u32,
    /// World position on the XZ/navigation plane as `[x, z]`.
    pub position: [f32; 2],
    /// Signal strength (finite, >= 0).
    pub strength: f32,
    /// Extra radius/extent (finite, >= 0), added to perception range for reach checks.
    pub radius: f32,
}

impl Stimulus {
    fn validate(&self) -> Result<(), AiError> {
        validate_finite_vec2(self.position, "stimulus.position")?;
        validate_finite_f32(self.strength, "stimulus.strength")?;
        validate_finite_f32(self.radius, "stimulus.radius")?;
        if self.strength < 0.0 {
            return Err(AiError::InvalidParameter(
                "stimulus.strength must be >= 0".to_owned(),
            ));
        }
        if self.radius < 0.0 {
            return Err(AiError::InvalidParameter(
                "stimulus.radius must be >= 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Observer state for perception queries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    /// Observer world position on the XZ/navigation plane as `[x, z]`.
    pub position: [f32; 2],
    /// Facing direction on the XZ/navigation plane. Zero vector means omnidirectional.
    pub facing: [f32; 2],
}

impl Observer {
    fn validate(&self) -> Result<(), AiError> {
        validate_finite_vec2(self.position, "observer.position")?;
        validate_finite_vec2(self.facing, "observer.facing")
    }
}

/// Configuration for [`Perception`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerceptionConfig {
    /// Maximum perception range in world units (finite, >= 0).
    pub max_range: f32,
    /// Half field-of-view angle in degrees (finite, 0..=180).
    pub half_fov_deg: f32,
    /// Maximum number of targets returned by one sense call.
    pub max_targets: usize,
}

impl PerceptionConfig {
    /// Validates the configuration.
    pub fn validate(&self) -> Result<(), AiError> {
        validate_finite_f32(self.max_range, "perception.max_range")?;
        validate_finite_f32(self.half_fov_deg, "perception.half_fov_deg")?;
        if self.max_range < 0.0 {
            return Err(AiError::InvalidParameter(
                "perception.max_range must be >= 0".to_owned(),
            ));
        }
        if !(0.0..=180.0).contains(&self.half_fov_deg) {
            return Err(AiError::InvalidParameter(
                "perception.half_fov_deg must be within 0..=180".to_owned(),
            ));
        }
        if self.max_targets == 0 {
            return Err(AiError::InvalidParameter(
                "perception.max_targets must be greater than zero".to_owned(),
            ));
        }
        if self.max_targets > MAX_PERCEIVED_TARGETS {
            return Err(AiError::LimitExceeded(format!(
                "perception.max_targets {} exceeds MAX_PERCEIVED_TARGETS {}",
                self.max_targets, MAX_PERCEIVED_TARGETS
            )));
        }
        Ok(())
    }
}

/// A perceived stimulus with computed perception metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerceivedTarget {
    pub id: u64,
    pub kind: u32,
    pub position: [f32; 2],
    pub distance: f32,
    pub strength: f32,
    /// `true` when the target passed range/FOV and optional LOS checks.
    pub visible: bool,
}

/// Deterministic perception query.
#[derive(Clone, Debug, PartialEq)]
pub struct Perception {
    config: PerceptionConfig,
}

impl Perception {
    /// Creates and validates a perception instance.
    pub fn new(config: PerceptionConfig) -> Result<Self, AiError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the configuration.
    #[must_use]
    pub fn config(&self) -> PerceptionConfig {
        self.config
    }

    /// Senses stimuli without grid line-of-sight occlusion.
    pub fn sense(
        &self,
        observer: Observer,
        stimuli: &[Stimulus],
    ) -> Result<Vec<PerceivedTarget>, AiError> {
        self.sense_with_grid(observer, stimuli, None)
    }

    /// Senses stimuli with optional nav-grid line-of-sight occlusion.
    ///
    /// When `grid` is provided, observer and stimulus positions are mapped to grid cells
    /// using [`NavGrid::world_to_grid`] and visibility requires
    /// [`NavGrid::line_of_sight`]. Grid mapping/LOS errors are returned as typed
    /// [`AiError::InvalidParameter`] / [`AiError::LimitExceeded`] with context.
    pub fn sense_with_grid(
        &self,
        observer: Observer,
        stimuli: &[Stimulus],
        grid: Option<&NavGrid>,
    ) -> Result<Vec<PerceivedTarget>, AiError> {
        self.config.validate()?;
        observer.validate()?;
        if stimuli.len() > MAX_PERCEPTION_STIMULI {
            return Err(AiError::LimitExceeded(format!(
                "stimulus count {} exceeds MAX_PERCEPTION_STIMULI {}",
                stimuli.len(),
                MAX_PERCEPTION_STIMULI
            )));
        }

        let facing = normalize_facing(observer.facing);
        let cos_limit = (self.config.half_fov_deg.to_radians()).cos();
        let mut out: Vec<PerceivedTarget> = Vec::new();
        for stimulus in stimuli {
            if let Some(target) =
                self.evaluate_stimulus(observer, facing, cos_limit, stimulus, grid)?
            {
                out.push(target);
            }
        }

        out.sort_by(|a, b| match a.distance.total_cmp(&b.distance) {
            std::cmp::Ordering::Equal => match a.id.cmp(&b.id) {
                std::cmp::Ordering::Equal => a.kind.cmp(&b.kind),
                other => other,
            },
            other => other,
        });

        if out.len() > self.config.max_targets {
            out.truncate(self.config.max_targets);
        }
        Ok(out)
    }

    fn evaluate_stimulus(
        &self,
        observer: Observer,
        facing: Option<[f32; 2]>,
        cos_limit: f32,
        stimulus: &Stimulus,
        grid: Option<&NavGrid>,
    ) -> Result<Option<PerceivedTarget>, AiError> {
        stimulus.validate()?;
        let dx = stimulus.position[0] - observer.position[0];
        let dy = stimulus.position[1] - observer.position[1];
        let distance = finite_distance(dx, dy, "perception distance is not finite")?;
        let effective_range = self.config.max_range + stimulus.radius;
        if !effective_range.is_finite() {
            return Err(AiError::InvalidParameter(
                "perception effective range is not finite".to_owned(),
            ));
        }
        if distance > effective_range {
            return Ok(None);
        }
        if !is_within_fov(
            facing,
            cos_limit,
            self.config.half_fov_deg,
            dx,
            dy,
            distance,
        )? {
            return Ok(None);
        }
        if !has_line_of_sight(observer, *stimulus, grid)? {
            return Ok(None);
        }
        Ok(Some(PerceivedTarget {
            id: stimulus.id,
            kind: stimulus.kind,
            position: stimulus.position,
            distance,
            strength: stimulus.strength,
            visible: true,
        }))
    }
}

fn normalize_facing(facing: [f32; 2]) -> Option<[f32; 2]> {
    let len_sq = facing[0] * facing[0] + facing[1] * facing[1];
    if len_sq <= 0.0 {
        return None;
    }
    let len = len_sq.sqrt();
    if !len.is_finite() || len <= 0.0 {
        return None;
    }
    Some([facing[0] / len, facing[1] / len])
}

fn finite_distance(dx: f32, dy: f32, message: &'static str) -> Result<f32, AiError> {
    let dist_sq = dx * dx + dy * dy;
    if !dist_sq.is_finite() {
        return Err(AiError::InvalidParameter(message.to_owned()));
    }
    let distance = dist_sq.sqrt();
    if !distance.is_finite() {
        return Err(AiError::InvalidParameter(message.to_owned()));
    }
    Ok(distance)
}

fn is_within_fov(
    facing: Option<[f32; 2]>,
    cos_limit: f32,
    half_fov_deg: f32,
    dx: f32,
    dy: f32,
    distance: f32,
) -> Result<bool, AiError> {
    let Some(facing_norm) = facing else {
        return Ok(true);
    };
    if half_fov_deg >= 180.0 || distance <= f32::EPSILON {
        return Ok(true);
    }
    let dir = [dx / distance, dy / distance];
    let dot = facing_norm[0] * dir[0] + facing_norm[1] * dir[1];
    if !dot.is_finite() {
        return Err(AiError::InvalidParameter(
            "perception dot product is not finite".to_owned(),
        ));
    }
    Ok(dot.clamp(-1.0, 1.0) >= cos_limit)
}

fn has_line_of_sight(
    observer: Observer,
    stimulus: Stimulus,
    grid: Option<&NavGrid>,
) -> Result<bool, AiError> {
    let Some(nav) = grid else {
        return Ok(true);
    };
    let observer_point = NavPoint::new(observer.position[0], observer.position[1]);
    let target_point = NavPoint::new(stimulus.position[0], stimulus.position[1]);
    let observer_cell = nav.world_to_grid(observer_point).map_err(|e| {
        AiError::InvalidParameter(format!(
            "perception observer is not mappable to nav grid: {e}"
        ))
    })?;
    let target_cell = nav.world_to_grid(target_point).map_err(|e| {
        AiError::InvalidParameter(format!(
            "perception stimulus {} is not mappable to nav grid: {e}",
            stimulus.id
        ))
    })?;
    nav.line_of_sight(observer_cell, target_cell)
        .map_err(|e| AiError::InvalidParameter(format!("perception LOS check failed: {e}")))
}

/// A remembered perceived target with decay timestamp.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemoryRecord {
    pub target: PerceivedTarget,
    pub last_seen_time: f32,
    pub expires_at: f32,
}

/// Simple deterministic perception memory with decay and limits.
#[derive(Clone, Debug, PartialEq)]
pub struct PerceptionMemory {
    records: BTreeMap<u64, MemoryRecord>,
    max_entries: usize,
    retention_seconds: f32,
}

impl PerceptionMemory {
    /// Creates a memory store.
    pub fn new(max_entries: usize, retention_seconds: f32) -> Result<Self, AiError> {
        if max_entries == 0 {
            return Err(AiError::InvalidParameter(
                "perception_memory.max_entries must be greater than zero".to_owned(),
            ));
        }
        if max_entries > MAX_PERCEPTION_MEMORY {
            return Err(AiError::LimitExceeded(format!(
                "perception_memory.max_entries {max_entries} exceeds MAX_PERCEPTION_MEMORY {MAX_PERCEPTION_MEMORY}"
            )));
        }
        validate_finite_f32(retention_seconds, "perception_memory.retention_seconds")?;
        if retention_seconds < 0.0 {
            return Err(AiError::InvalidParameter(
                "perception_memory.retention_seconds must be >= 0".to_owned(),
            ));
        }
        Ok(Self {
            records: BTreeMap::new(),
            max_entries,
            retention_seconds,
        })
    }

    /// Returns current records (including expired ones not yet pruned).
    #[must_use]
    pub fn records(&self) -> &BTreeMap<u64, MemoryRecord> {
        &self.records
    }

    /// Returns number of records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns true when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Clears all records.
    pub fn clear(&mut self) {
        self.records.clear();
    }

    /// Removes expired records for `time`.
    pub fn prune(&mut self, time: f32) -> Result<usize, AiError> {
        validate_finite_f32(time, "perception_memory.time")?;
        let before = self.records.len();
        self.records.retain(|_, rec| rec.expires_at >= time);
        Ok(before.saturating_sub(self.records.len()))
    }

    /// Remembers/updates a perceived target at `time`.
    pub fn remember(&mut self, target: PerceivedTarget, time: f32) -> Result<(), AiError> {
        validate_finite_f32(time, "perception_memory.time")?;
        validate_finite_f32(target.distance, "perception_memory.target.distance")?;
        validate_finite_f32(target.strength, "perception_memory.target.strength")?;
        validate_finite_vec2(target.position, "perception_memory.target.position")?;
        if target.distance < 0.0 {
            return Err(AiError::InvalidParameter(
                "perception_memory.target.distance must be >= 0".to_owned(),
            ));
        }
        if target.strength < 0.0 {
            return Err(AiError::InvalidParameter(
                "perception_memory.target.strength must be >= 0".to_owned(),
            ));
        }
        let expires_at = time + self.retention_seconds;
        if !expires_at.is_finite() {
            return Err(AiError::InvalidParameter(
                "perception_memory expiry time is not finite".to_owned(),
            ));
        }
        let record = MemoryRecord {
            target,
            last_seen_time: time,
            expires_at,
        };
        self.records.insert(target.id, record);
        self.enforce_limit()?;
        Ok(())
    }

    /// Remembers all visible targets from a sense result.
    pub fn remember_sensed(
        &mut self,
        targets: &[PerceivedTarget],
        time: f32,
    ) -> Result<(), AiError> {
        if targets.len() > MAX_PERCEIVED_TARGETS {
            return Err(AiError::LimitExceeded(format!(
                "perceived target count {} exceeds MAX_PERCEIVED_TARGETS {}",
                targets.len(),
                MAX_PERCEIVED_TARGETS
            )));
        }
        for target in targets {
            if target.visible {
                self.remember(*target, time)?;
            }
        }
        Ok(())
    }

    fn enforce_limit(&mut self) -> Result<(), AiError> {
        while self.records.len() > self.max_entries {
            // Deterministic eviction: oldest expiry, then farthest, then largest id.
            let mut evict_id: Option<u64> = None;
            let mut evict_key: Option<(u32, u32, u64)> = None;
            for (id, rec) in &self.records {
                let key = (rec.expires_at.to_bits(), rec.target.distance.to_bits(), *id);
                let better = match evict_key {
                    None => true,
                    Some(cur) => {
                        // Smallest expires_at first, then largest distance, then largest id.
                        let cur_exp = f32::from_bits(cur.0);
                        let rec_exp = f32::from_bits(key.0);
                        match rec_exp.total_cmp(&cur_exp) {
                            std::cmp::Ordering::Less => true,
                            std::cmp::Ordering::Greater => false,
                            std::cmp::Ordering::Equal => {
                                let cur_dist = f32::from_bits(cur.1);
                                let rec_dist = f32::from_bits(key.1);
                                match rec_dist.total_cmp(&cur_dist) {
                                    std::cmp::Ordering::Greater => true,
                                    std::cmp::Ordering::Less => false,
                                    std::cmp::Ordering::Equal => key.2 > cur.2,
                                }
                            }
                        }
                    }
                };
                if better {
                    evict_key = Some(key);
                    evict_id = Some(*id);
                }
            }
            if let Some(id) = evict_id {
                self.records.remove(&id);
            } else {
                break;
            }
        }
        Ok(())
    }
}
/// Maximum number of actions in a utility brain.
pub const MAX_UTILITY_ACTIONS: usize = 1024;
/// Maximum number of considerations per utility action.
pub const MAX_UTILITY_CONSIDERATIONS: usize = 256;
/// Maximum number of curve points in a utility consideration.
pub const MAX_UTILITY_CURVE_POINTS: usize = 64;

/// Linear curve point `[input, output]` for utility scoring.
pub type UtilityCurvePoint = [f32; 2];

/// A single utility consideration read from the blackboard.
#[derive(Clone, Debug, PartialEq)]
pub struct UtilityConsideration {
    /// Blackboard key to read (`Float`, `Int`, or `Bool`).
    pub key: String,
    /// Piecewise-linear curve points `[input, output]`, sorted by input ascending.
    /// Output is clamped to 0..=1 after interpolation.
    pub curve: Vec<UtilityCurvePoint>,
    /// Blend weight in 0..=1. `1.0` = full effect, `0.0` = ignores consideration.
    pub weight: f32,
    /// Inverts the normalized score (`1.0 - score`) before weighting.
    pub invert: bool,
}

impl UtilityConsideration {
    /// Validates the consideration.
    pub fn validate(&self) -> Result<(), AiError> {
        validate_key(&self.key)?;
        validate_finite_f32(self.weight, "utility.weight")?;
        if !(0.0..=1.0).contains(&self.weight) {
            return Err(AiError::InvalidParameter(
                "utility.weight must be within 0..=1".to_owned(),
            ));
        }
        if self.curve.len() < 2 {
            return Err(AiError::InvalidParameter(
                "utility curve must contain at least 2 points".to_owned(),
            ));
        }
        if self.curve.len() > MAX_UTILITY_CURVE_POINTS {
            return Err(AiError::LimitExceeded(format!(
                "utility curve point count {} exceeds MAX_UTILITY_CURVE_POINTS {}",
                self.curve.len(),
                MAX_UTILITY_CURVE_POINTS
            )));
        }
        let mut prev_x: Option<f32> = None;
        for point in &self.curve {
            validate_finite_f32(point[0], "utility.curve.input")?;
            validate_finite_f32(point[1], "utility.curve.output")?;
            if let Some(px) = prev_x {
                if point[0] < px {
                    return Err(AiError::InvalidParameter(
                        "utility curve points must be sorted by input ascending".to_owned(),
                    ));
                }
            }
            prev_x = Some(point[0]);
        }
        Ok(())
    }

    fn evaluate(&self, bb: &Blackboard) -> Result<f32, AiError> {
        self.validate()?;
        let input = read_numeric_blackboard_value(bb, &self.key)?;
        let mut score = eval_linear_curve(&self.curve, input)?;
        if self.invert {
            score = 1.0 - score;
        }
        if !score.is_finite() {
            return Err(AiError::InvalidParameter(
                "utility consideration score is not finite".to_owned(),
            ));
        }
        let score = score.clamp(0.0, 1.0);
        // Blend by weight: weight=0 => neutral 1.0, weight=1 => score.
        let weighted = (1.0 - self.weight) + self.weight * score;
        if !weighted.is_finite() {
            return Err(AiError::InvalidParameter(
                "utility weighted score is not finite".to_owned(),
            ));
        }
        Ok(weighted.clamp(0.0, 1.0))
    }
}

fn read_numeric_blackboard_value(bb: &Blackboard, key: &str) -> Result<f32, AiError> {
    let value = bb.get_checked(key)?;
    match value {
        AiValue::Float(v) => {
            validate_finite_f32(*v, "utility.input")?;
            Ok(*v)
        }
        AiValue::Int(v) => {
            let f = *v as f32;
            if !f.is_finite() {
                return Err(AiError::InvalidParameter(
                    "utility input integer is not representable as finite f32".to_owned(),
                ));
            }
            Ok(f)
        }
        AiValue::Bool(v) => Ok(if *v { 1.0 } else { 0.0 }),
        other => Err(type_mismatch(key, "float/int/bool", other.type_name())),
    }
}

fn eval_linear_curve(points: &[[f32; 2]], input: f32) -> Result<f32, AiError> {
    validate_finite_f32(input, "utility.input")?;
    if points.len() < 2 {
        return Err(AiError::InvalidParameter(
            "utility curve must contain at least 2 points".to_owned(),
        ));
    }
    // Clamp to first/last X range.
    let first = points[0];
    if input <= first[0] {
        return Ok(first[1].clamp(0.0, 1.0));
    }
    let last = points[points.len() - 1];
    if input >= last[0] {
        return Ok(last[1].clamp(0.0, 1.0));
    }
    let mut i = 0usize;
    while i + 1 < points.len() {
        let a = points[i];
        let b = points[i + 1];
        if input >= a[0] && input <= b[0] {
            let dx = b[0] - a[0];
            let t = if dx.abs() <= f32::EPSILON {
                0.0
            } else {
                ((input - a[0]) / dx).clamp(0.0, 1.0)
            };
            let y = a[1] + (b[1] - a[1]) * t;
            if !y.is_finite() {
                return Err(AiError::InvalidParameter(
                    "utility curve interpolation produced non-finite value".to_owned(),
                ));
            }
            return Ok(y.clamp(0.0, 1.0));
        }
        i += 1;
    }
    Ok(last[1].clamp(0.0, 1.0))
}

/// A utility-scored action candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct UtilityAction {
    /// Stable action name/id label.
    pub name: String,
    /// Base score multiplier (finite, 0..=1).
    pub base_score: f32,
    /// Considerations multiplied into the score.
    pub considerations: Vec<UtilityConsideration>,
}

impl UtilityAction {
    /// Validates the action definition.
    pub fn validate(&self) -> Result<(), AiError> {
        if self.name.is_empty() {
            return Err(AiError::InvalidParameter(
                "utility action name must not be empty".to_owned(),
            ));
        }
        if self.name.chars().count() > MAX_BLACKBOARD_KEY_LEN {
            return Err(AiError::LimitExceeded(format!(
                "utility action name length {} exceeds MAX_BLACKBOARD_KEY_LEN {}",
                self.name.chars().count(),
                MAX_BLACKBOARD_KEY_LEN
            )));
        }
        validate_finite_f32(self.base_score, "utility.base_score")?;
        if !(0.0..=1.0).contains(&self.base_score) {
            return Err(AiError::InvalidParameter(
                "utility.base_score must be within 0..=1".to_owned(),
            ));
        }
        if self.considerations.len() > MAX_UTILITY_CONSIDERATIONS {
            return Err(AiError::LimitExceeded(format!(
                "utility consideration count {} exceeds MAX_UTILITY_CONSIDERATIONS {}",
                self.considerations.len(),
                MAX_UTILITY_CONSIDERATIONS
            )));
        }
        for consideration in &self.considerations {
            consideration.validate()?;
        }
        Ok(())
    }

    fn score(&self, bb: &Blackboard) -> Result<f32, AiError> {
        self.validate()?;
        let mut score = self.base_score;
        for consideration in &self.considerations {
            let c = consideration.evaluate(bb)?;
            score *= c;
            if !score.is_finite() {
                return Err(AiError::InvalidParameter(
                    "utility action score is not finite".to_owned(),
                ));
            }
        }
        Ok(score.clamp(0.0, 1.0))
    }
}

/// Result of evaluating a utility action.
#[derive(Clone, Debug, PartialEq)]
pub struct UtilityScore {
    pub action_index: usize,
    pub name: String,
    pub score: f32,
}

/// Deterministic utility selector/brain.
#[derive(Clone, Debug, PartialEq)]
pub struct UtilityBrain {
    actions: Vec<UtilityAction>,
}

impl UtilityBrain {
    /// Creates and validates a utility brain.
    pub fn new(actions: Vec<UtilityAction>) -> Result<Self, AiError> {
        if actions.is_empty() {
            return Err(AiError::InvalidParameter(
                "utility brain must contain at least one action".to_owned(),
            ));
        }
        if actions.len() > MAX_UTILITY_ACTIONS {
            return Err(AiError::LimitExceeded(format!(
                "utility action count {} exceeds MAX_UTILITY_ACTIONS {}",
                actions.len(),
                MAX_UTILITY_ACTIONS
            )));
        }
        for action in &actions {
            action.validate()?;
        }
        Ok(Self { actions })
    }

    /// Validates brain invariants.
    pub fn validate(&self) -> Result<(), AiError> {
        if self.actions.is_empty() {
            return Err(AiError::InvalidParameter(
                "utility brain must contain at least one action".to_owned(),
            ));
        }
        if self.actions.len() > MAX_UTILITY_ACTIONS {
            return Err(AiError::LimitExceeded(format!(
                "utility action count {} exceeds MAX_UTILITY_ACTIONS {}",
                self.actions.len(),
                MAX_UTILITY_ACTIONS
            )));
        }
        for action in &self.actions {
            action.validate()?;
        }
        Ok(())
    }

    /// Returns actions.
    #[must_use]
    pub fn actions(&self) -> &[UtilityAction] {
        &self.actions
    }

    /// Evaluates all actions deterministically.
    pub fn evaluate(&self, bb: &Blackboard) -> Result<Vec<UtilityScore>, AiError> {
        if self.actions.is_empty() {
            return Err(AiError::InvalidParameter(
                "utility brain must contain at least one action".to_owned(),
            ));
        }
        if self.actions.len() > MAX_UTILITY_ACTIONS {
            return Err(AiError::LimitExceeded(format!(
                "utility action count {} exceeds MAX_UTILITY_ACTIONS {}",
                self.actions.len(),
                MAX_UTILITY_ACTIONS
            )));
        }
        let mut out = Vec::with_capacity(self.actions.len());
        for (index, action) in self.actions.iter().enumerate() {
            let score = action.score(bb)?;
            out.push(UtilityScore {
                action_index: index,
                name: action.name.clone(),
                score,
            });
        }
        Ok(out)
    }

    /// Selects the best action (highest score, then lowest action index).
    pub fn select(&self, bb: &Blackboard) -> Result<UtilityScore, AiError> {
        let scores = self.evaluate(bb)?;
        select_best_utility_score(&scores)
    }

    /// Alias for [`Self::select`] for context-style call sites.
    pub fn select_from_context(&self, bb: &Blackboard) -> Result<UtilityScore, AiError> {
        self.select(bb)
    }

    /// Evaluates and writes the selected action index to blackboard as `AiValue::Int`.
    ///
    /// Also writes score to `score_key` when provided.
    pub fn select_to_blackboard(
        &self,
        bb: &mut Blackboard,
        selected_index_key: &str,
        selected_score_key: Option<&str>,
    ) -> Result<UtilityScore, AiError> {
        let selected = self.select(bb)?;
        bb.set(
            selected_index_key.to_owned(),
            AiValue::Int(selected.action_index as i64),
        )?;
        if let Some(score_key) = selected_score_key {
            bb.set(score_key.to_owned(), AiValue::Float(selected.score))?;
        }
        Ok(selected)
    }
}

fn select_best_utility_score(scores: &[UtilityScore]) -> Result<UtilityScore, AiError> {
    let mut best: Option<&UtilityScore> = None;
    for score in scores {
        validate_finite_f32(score.score, "utility.score")?;
        if !(0.0..=1.0).contains(&score.score) {
            return Err(AiError::InvalidParameter(
                "utility.score must be within 0..=1".to_owned(),
            ));
        }
        let is_better = match best {
            None => true,
            Some(current) => match score.score.total_cmp(&current.score) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => {
                    // Deterministic tie-break: lower action index, then name.
                    match score.action_index.cmp(&current.action_index) {
                        std::cmp::Ordering::Less => true,
                        std::cmp::Ordering::Greater => false,
                        std::cmp::Ordering::Equal => score.name < current.name,
                    }
                }
            },
        };
        if is_better {
            best = Some(score);
        }
    }
    best.cloned().ok_or_else(|| {
        AiError::InvalidParameter("utility brain must contain at least one action".to_owned())
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::navgrid::NavPoint;

    fn bb() -> Blackboard {
        Blackboard::new()
    }

    #[test]
    fn blackboard_set_get_typed_and_remove() {
        let mut b = bb();
        b.set("alive", AiValue::Bool(true)).unwrap();
        b.set("hp", AiValue::Int(10)).unwrap();
        b.set("speed", AiValue::Float(1.5)).unwrap();
        b.set("pos", AiValue::Vec2([1.0, 2.0])).unwrap();
        b.set("p3", AiValue::Vec3([1.0, 2.0, 3.0])).unwrap();
        assert!(b.contains("alive"));
        assert!(b.get_bool("alive").unwrap());
        assert_eq!(b.get_int("hp").unwrap(), 10);
        assert_eq!(b.get_float("speed").unwrap(), 1.5);
        assert_eq!(b.get_vec2("pos").unwrap(), [1.0, 2.0]);
        assert_eq!(b.get_vec3("p3").unwrap(), [1.0, 2.0, 3.0]);
        assert_eq!(b.len(), 5);
        let removed = b.remove("hp").unwrap();
        assert_eq!(removed, AiValue::Int(10));
        assert!(!b.contains("hp"));
        b.clear();
        assert!(b.is_empty());
    }

    #[test]
    fn blackboard_type_mismatch_and_missing() {
        let mut b = bb();
        b.set("v", AiValue::Bool(true)).unwrap();
        let err = b.get_int("v").unwrap_err();
        assert!(matches!(err, AiError::TypeMismatch { .. }));
        let err = b.get_float("missing").unwrap_err();
        assert!(matches!(err, AiError::MissingKey(_)));
    }

    #[test]
    fn blackboard_rejects_nan_inf_and_bad_keys() {
        let mut b = bb();
        assert!(matches!(
            b.set("x", AiValue::Float(f32::NAN)).unwrap_err(),
            AiError::NonFinite("blackboard float")
        ));
        assert!(matches!(
            b.set("x", AiValue::Vec2([0.0, f32::INFINITY])).unwrap_err(),
            AiError::NonFinite("blackboard vec2")
        ));
        assert!(matches!(
            b.set("x", AiValue::Vec3([f32::NEG_INFINITY, 0.0, 1.0]))
                .unwrap_err(),
            AiError::NonFinite("blackboard vec3")
        ));
        assert!(matches!(
            b.set("", AiValue::Bool(true)).unwrap_err(),
            AiError::InvalidParameter(_)
        ));
        let long_key = "k".repeat(MAX_BLACKBOARD_KEY_LEN + 1);
        assert!(matches!(
            b.set(long_key, AiValue::Bool(true)).unwrap_err(),
            AiError::LimitExceeded(_)
        ));
    }

    #[test]
    fn blackboard_key_limit() {
        let mut b = bb();
        for i in 0..MAX_BLACKBOARD_KEYS {
            b.set(format!("k{i}"), AiValue::Int(i as i64)).unwrap();
        }
        let err = b.set("overflow", AiValue::Int(1)).unwrap_err();
        assert!(matches!(err, AiError::TooManyKeys { .. }));
        // replacing existing key is allowed
        b.set("k0", AiValue::Int(999)).unwrap();
        assert_eq!(b.get_int("k0").unwrap(), 999);
    }

    #[test]
    fn sequence_breaks_on_failure_and_resumes_on_running() {
        let mut b = bb();
        b.set("a", AiValue::Bool(false)).unwrap();
        b.set("b", AiValue::Bool(true)).unwrap();
        let mut tree = BehaviorTree::new(BtNode::sequence(vec![
            BtNode::action(Action::SetBool {
                key: "a".to_owned(),
                value: true,
            }),
            BtNode::action(Action::Wait { seconds: 1.0 }),
            BtNode::action(Action::SetBool {
                key: "b".to_owned(),
                value: false,
            }),
        ]))
        .unwrap();

        let s1 = tree.tick(&mut b, 0.25).unwrap();
        assert_eq!(s1, BtStatus::Running);
        assert!(b.get_bool("a").unwrap());
        assert!(b.get_bool("b").unwrap()); // not reached yet

        let s2 = tree.tick(&mut b, 0.25).unwrap();
        assert_eq!(s2, BtStatus::Running);
        assert!(b.get_bool("b").unwrap());

        let s3 = tree.tick(&mut b, 0.6).unwrap();
        assert_eq!(s3, BtStatus::Success);
        assert!(!b.get_bool("b").unwrap());

        // Failure case
        let mut tree2 = BehaviorTree::new(BtNode::sequence(vec![
            BtNode::condition(CompareCondition {
                key: "a".to_owned(),
                op: CompareOp::Eq,
                value: AiValue::Bool(false),
            }),
            BtNode::action(Action::SetBool {
                key: "b".to_owned(),
                value: true,
            }),
        ]))
        .unwrap();
        let s = tree2.tick(&mut b, 0.1).unwrap();
        assert_eq!(s, BtStatus::Failure);
        assert!(!b.get_bool("b").unwrap()); // not executed
    }

    #[test]
    fn selector_returns_success_on_first_success() {
        let mut b = bb();
        b.set("x", AiValue::Int(1)).unwrap();
        let mut tree = BehaviorTree::new(BtNode::selector(vec![
            BtNode::condition(CompareCondition {
                key: "x".to_owned(),
                op: CompareOp::Eq,
                value: AiValue::Int(2),
            }),
            BtNode::action(Action::SetInt {
                key: "x".to_owned(),
                value: 42,
            }),
            BtNode::action(Action::SetInt {
                key: "x".to_owned(),
                value: 99,
            }),
        ]))
        .unwrap();
        let s = tree.tick(&mut b, 0.0).unwrap();
        assert_eq!(s, BtStatus::Success);
        assert_eq!(b.get_int("x").unwrap(), 42);
    }

    #[test]
    fn invert_succeed_fail_and_repeat() {
        let mut b = bb();
        b.set("flag", AiValue::Bool(false)).unwrap();
        let mut inv = BehaviorTree::new(BtNode::invert(BtNode::condition(CompareCondition {
            key: "flag".to_owned(),
            op: CompareOp::Eq,
            value: AiValue::Bool(true),
        })))
        .unwrap();
        assert_eq!(inv.tick(&mut b, 0.0).unwrap(), BtStatus::Success);

        let mut ok = BehaviorTree::new(BtNode::succeed(BtNode::condition(CompareCondition {
            key: "flag".to_owned(),
            op: CompareOp::Eq,
            value: AiValue::Bool(true),
        })))
        .unwrap();
        assert_eq!(ok.tick(&mut b, 0.0).unwrap(), BtStatus::Success);

        let mut bad = BehaviorTree::new(BtNode::fail(BtNode::action(Action::SetBool {
            key: "flag".to_owned(),
            value: true,
        })))
        .unwrap();
        assert_eq!(bad.tick(&mut b, 0.0).unwrap(), BtStatus::Failure);
        assert!(b.get_bool("flag").unwrap()); // action ran

        let mut b2 = bb();
        b2.set("n", AiValue::Int(0)).unwrap();
        // Repeat a sequence that increments n via SetInt is not possible without custom action,
        // so use MoveToward-like effect? Easier: use Wait(0) as success action and count ticks.
        let mut rep = BehaviorTree::new(BtNode::repeat(
            BtNode::action(Action::SetBool {
                key: "done".to_owned(),
                value: true,
            }),
            3,
        ))
        .unwrap();
        b2.set("done", AiValue::Bool(false)).unwrap();
        let s = rep.tick(&mut b2, 0.0).unwrap();
        assert_eq!(s, BtStatus::Success);
        assert!(b2.get_bool("done").unwrap());
    }

    #[test]
    fn repeat_with_running_child_counts_iterations() {
        let mut b = bb();
        // Repeat 2 times a wait of 0.5s. Each iteration completes when accumulated dt >= 0.5.
        let mut tree = BehaviorTree::new(BtNode::repeat(
            BtNode::action(Action::Wait { seconds: 0.5 }),
            2,
        ))
        .unwrap();
        // Iteration 1: 0.3 < 0.5 => Running.
        assert_eq!(tree.tick(&mut b, 0.3).unwrap(), BtStatus::Running);
        // Iteration 1 completes (0.6 >= 0.5), loop starts iteration 2 in same tick with same dt (0.3) => Running.
        assert_eq!(tree.tick(&mut b, 0.3).unwrap(), BtStatus::Running);
        // Iteration 2 accumulates to 0.6 >= 0.5 => Success, repeat completes.
        assert_eq!(tree.tick(&mut b, 0.3).unwrap(), BtStatus::Success);

        // After completion, repeating again starts fresh.
        assert_eq!(tree.tick(&mut b, 0.3).unwrap(), BtStatus::Running);
    }

    #[test]
    fn cooldown_blocks_after_success() {
        let mut b = bb();
        b.set("v", AiValue::Int(0)).unwrap();
        let mut tree = BehaviorTree::new(BtNode::cooldown(
            BtNode::action(Action::SetInt {
                key: "v".to_owned(),
                value: 1,
            }),
            1.0,
        ))
        .unwrap();
        // First tick: ready, action succeeds => returns Success, starts cooldown.
        assert_eq!(tree.tick(&mut b, 0.0).unwrap(), BtStatus::Success);
        // Now cooling down.
        assert_eq!(tree.tick(&mut b, 0.4).unwrap(), BtStatus::Failure);
        assert_eq!(tree.tick(&mut b, 0.4).unwrap(), BtStatus::Failure);
        // Total 0.8 < 1.0 still cooling. Next tick adds 0.3 => 1.1 >= 1.0 becomes ready and ticks child.
        b.set("v", AiValue::Int(0)).unwrap();
        assert_eq!(tree.tick(&mut b, 0.3).unwrap(), BtStatus::Success);
        assert_eq!(b.get_int("v").unwrap(), 1);
    }

    #[test]
    fn validation_rejects_bad_trees() {
        let err = BehaviorTree::new(BtNode::sequence(vec![])).unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));

        let err = BehaviorTree::new(BtNode::selector(vec![])).unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));

        let err = BehaviorTree::new(BtNode::repeat(
            BtNode::action(Action::SetBool {
                key: "k".to_owned(),
                value: true,
            }),
            0,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));

        let err = BehaviorTree::new(BtNode::cooldown(
            BtNode::action(Action::SetBool {
                key: "k".to_owned(),
                value: true,
            }),
            f32::NAN,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::NonFinite("cooldown seconds")));

        let err = BehaviorTree::new(BtNode::cooldown(
            BtNode::action(Action::SetBool {
                key: "k".to_owned(),
                value: true,
            }),
            -1.0,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));

        // too deep
        let mut node = BtNode::action(Action::SetBool {
            key: "k".to_owned(),
            value: true,
        });
        for _ in 0..(MAX_BT_DEPTH + 5) {
            node = BtNode::invert(node);
        }
        let err = BehaviorTree::new(node).unwrap_err();
        assert!(matches!(err, AiError::TooDeep { .. }));

        // too many nodes
        let mut children: Vec<BtNode> = Vec::new();
        for _ in 0..300 {
            children.push(BtNode::action(Action::SetBool {
                key: "k".to_owned(),
                value: true,
            }));
        }
        // Nest to exceed MAX_BT_NODES: 1 + 300 + ... build wide tree
        let mut root_children: Vec<BtNode> = Vec::new();
        for _ in 0..20 {
            let mut inner: Vec<BtNode> = Vec::new();
            for _ in 0..250 {
                inner.push(BtNode::action(Action::SetBool {
                    key: "k".to_owned(),
                    value: true,
                }));
            }
            root_children.push(BtNode::sequence(inner));
        }
        let err = BehaviorTree::new(BtNode::sequence(root_children)).unwrap_err();
        assert!(matches!(
            err,
            AiError::TooManyNodes { .. } | AiError::InvalidTree(_)
        ));
    }

    #[test]
    fn condition_compare_and_type_errors() {
        let mut b = bb();
        b.set("i", AiValue::Int(5)).unwrap();
        b.set("f", AiValue::Float(1.0)).unwrap();
        b.set("flag", AiValue::Bool(true)).unwrap();
        let mut t = BehaviorTree::new(BtNode::condition(CompareCondition {
            key: "i".to_owned(),
            op: CompareOp::Gt,
            value: AiValue::Int(3),
        }))
        .unwrap();
        assert_eq!(t.tick(&mut b, 0.0).unwrap(), BtStatus::Success);
        t = BehaviorTree::new(BtNode::condition(CompareCondition {
            key: "f".to_owned(),
            op: CompareOp::Le,
            value: AiValue::Float(1.0),
        }))
        .unwrap();
        assert_eq!(t.tick(&mut b, 0.0).unwrap(), BtStatus::Success);

        // type mismatch
        let mut t2 = BehaviorTree::new(BtNode::condition(CompareCondition {
            key: "i".to_owned(),
            op: CompareOp::Eq,
            value: AiValue::Float(5.0),
        }))
        .unwrap();
        let err = t2.tick(&mut b, 0.0).unwrap_err();
        assert!(matches!(err, AiError::TypeMismatch { .. }));

        // missing key
        let mut t3 = BehaviorTree::new(BtNode::condition(CompareCondition {
            key: "nope".to_owned(),
            op: CompareOp::Eq,
            value: AiValue::Bool(true),
        }))
        .unwrap();
        let err = t3.tick(&mut b, 0.0).unwrap_err();
        assert!(matches!(err, AiError::MissingKey(_)));

        // ordered compare on bool rejected at validation
        let err = BehaviorTree::new(BtNode::condition(CompareCondition {
            key: "flag".to_owned(),
            op: CompareOp::Lt,
            value: AiValue::Bool(false),
        }))
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));
    }

    #[test]
    fn move_toward_action_updates_blackboard() {
        let mut b = bb();
        b.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        b.set("target", AiValue::Vec2([10.0, 0.0])).unwrap();
        let mut tree = BehaviorTree::new(BtNode::action(Action::MoveToward {
            position_key: "pos".to_owned(),
            target_key: "target".to_owned(),
            speed: 2.0,
            arrive_radius: 0.5,
        }))
        .unwrap();
        let s1 = tree.tick(&mut b, 1.0).unwrap();
        assert_eq!(s1, BtStatus::Running);
        assert_eq!(b.get_vec2("pos").unwrap(), [2.0, 0.0]);
        let s2 = tree.tick(&mut b, 10.0).unwrap();
        assert_eq!(s2, BtStatus::Success);
        let p = b.get_vec2("pos").unwrap();
        assert!((p[0] - 10.0).abs() <= 0.5 + 0.001);
        assert!(p[1].abs() < 0.001);
    }

    #[test]
    fn steering_seek_flee_arrive_and_integrate() {
        let v = seek([0.0, 0.0], [10.0, 0.0], 5.0).unwrap();
        assert_eq!(v, [5.0, 0.0]);
        let v = flee([0.0, 0.0], [10.0, 0.0], 5.0).unwrap();
        assert_eq!(v, [-5.0, 0.0]);

        // arrive slows down inside radius
        let far = arrive([0.0, 0.0], [10.0, 0.0], 5.0, 4.0).unwrap();
        assert_eq!(far, [5.0, 0.0]);
        let near = arrive([8.0, 0.0], [10.0, 0.0], 5.0, 4.0).unwrap();
        assert!(near[0] > 0.0 && near[0] < 5.0);
        let at = arrive([10.0, 0.0], [10.0, 0.0], 5.0, 4.0).unwrap();
        assert_eq!(at, [0.0, 0.0]);

        // integrate clamps speed
        let (pos, vel) = integrate([0.0, 0.0], [10.0, 0.0], [100.0, 0.0], 5.0, 1.0).unwrap();
        assert_eq!(vel, [5.0, 0.0]);
        assert_eq!(pos, [5.0, 0.0]);
    }

    #[test]
    fn steering_invalid_inputs() {
        assert!(matches!(
            seek([f32::NAN, 0.0], [0.0, 0.0], 1.0),
            Err(AiError::NonFinite(_))
        ));
        assert!(matches!(
            flee([0.0, 0.0], [0.0, f32::INFINITY], 1.0),
            Err(AiError::NonFinite(_))
        ));
        assert!(matches!(
            arrive([0.0, 0.0], [1.0, 0.0], 1.0, 0.0),
            Err(AiError::InvalidParameter(_))
        ));
        assert!(matches!(
            arrive([0.0, 0.0], [1.0, 0.0], -1.0, 1.0),
            Err(AiError::InvalidParameter(_))
        ));
        assert!(matches!(
            integrate([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], 1.0, -1.0),
            Err(AiError::InvalidParameter(_))
        ));
        assert!(matches!(
            integrate([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], -1.0, 1.0),
            Err(AiError::InvalidParameter(_))
        ));
        assert!(matches!(
            separation([0.0, 0.0], &[[0.0, f32::NAN]], 1.0),
            Err(AiError::NonFinite(_))
        ));
        assert!(matches!(
            avoidance([0.0, 0.0], [1.0, 0.0], [1.0, 0.0], 0.0),
            Err(AiError::InvalidParameter(_))
        ));
    }

    #[test]
    fn wander_is_deterministic_and_finite() {
        let mut a = SteeringAgent::new(12345);
        let mut b = SteeringAgent::new(12345);
        let va = a.wander(3.0).unwrap();
        let vb = b.wander(3.0).unwrap();
        assert_eq!(va, vb);
        assert!(va[0].is_finite() && va[1].is_finite());
        let len = (va[0] * va[0] + va[1] * va[1]).sqrt();
        assert!(len <= 3.0 + 0.001);
        // different seed gives different sequence (usually)
        let mut c = SteeringAgent::new(999);
        let vc = c.wander(3.0).unwrap();
        assert!(vc[0].is_finite());
    }

    #[test]
    fn separation_and_avoidance_basic() {
        let v = separation([0.0, 0.0], &[[0.5, 0.0], [0.0, 0.5]], 2.0).unwrap();
        assert!(v[0] < 0.0);
        assert!(v[1] < 0.0);

        let av = avoidance([0.0, 0.0], [1.0, 0.0], [1.0, 0.0], 2.0).unwrap();
        // moving toward obstacle => push away (negative x)
        assert!(av[0] < 0.0);
        let none = avoidance([0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], 2.0).unwrap();
        assert_eq!(none, [0.0, 0.0]);
    }

    #[test]
    fn follow_path_advances_and_reaches_goal() {
        let path = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let r1 = follow_path([0.0, 0.0], &path, 0, 0.5, 1.0, 0.1).unwrap();
        assert!(!r1.arrived);
        assert!(r1.position[0] > 0.0);
        let r2 = follow_path(r1.position, &path, r1.waypoint_index, 1.0, 10.0, 0.1).unwrap();
        assert!(r2.arrived);
        assert!((r2.position[0] - 1.0).abs() < 0.2);
        assert!((r2.position[1] - 1.0).abs() < 0.2);
    }

    #[test]
    fn follow_nav_points_convenience() {
        let path = vec![NavPoint::new(0.0, 0.0), NavPoint::new(1.0, 0.0)];
        let r = follow_nav_points([0.0, 0.0], &path, 0, 1.0, 1.0, 0.01).unwrap();
        assert!(r.arrived || r.position[0] > 0.0);
    }

    #[test]
    fn follow_path_rejects_invalid_inputs() {
        let path = vec![[0.0, 0.0], [1.0, 0.0]];
        assert!(matches!(
            follow_path([f32::NAN, 0.0], &path, 0, 1.0, 1.0, 0.1),
            Err(AiError::NonFinite(_))
        ));
        assert!(matches!(
            follow_path([0.0, 0.0], &path, 0, -1.0, 1.0, 0.1),
            Err(AiError::InvalidParameter(_))
        ));
        assert!(matches!(
            follow_path([0.0, 0.0], &path, 0, 1.0, -1.0, 0.1),
            Err(AiError::InvalidParameter(_))
        ));
    }

    #[test]
    fn determinism_repeated_runs() {
        let build = || {
            let mut bb = Blackboard::new();
            bb.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();
            bb.set("target", AiValue::Vec2([5.0, 0.0])).unwrap();
            let tree = BehaviorTree::new(BtNode::sequence(vec![
                BtNode::action(Action::MoveToward {
                    position_key: "pos".to_owned(),
                    target_key: "target".to_owned(),
                    speed: 1.0,
                    arrive_radius: 0.1,
                }),
                BtNode::action(Action::SetBool {
                    key: "done".to_owned(),
                    value: true,
                }),
            ]))
            .unwrap();
            (bb, tree)
        };
        let (mut bb1, mut t1) = build();
        let (mut bb2, mut t2) = build();
        let mut last = BtStatus::Running;
        for _ in 0..10 {
            let s1 = t1.tick(&mut bb1, 0.5).unwrap();
            let s2 = t2.tick(&mut bb2, 0.5).unwrap();
            assert_eq!(s1, s2);
            assert_eq!(bb1, bb2);
            last = s1;
        }
        assert_eq!(last, BtStatus::Success);
        assert!(bb1.get_bool("done").unwrap());
    }

    #[test]
    fn no_panic_on_large_invalid_inputs() {
        let mut b = bb();
        // huge dt / speed but finite
        b.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        b.set("target", AiValue::Vec2([1.0, 0.0])).unwrap();
        let mut t = BehaviorTree::new(BtNode::action(Action::MoveToward {
            position_key: "pos".to_owned(),
            target_key: "target".to_owned(),
            speed: f32::MAX,
            arrive_radius: 0.0,
        }))
        .unwrap();
        let _ = t.tick(&mut b, f32::MAX);

        // invalid dt
        let err = t.tick(&mut b, f32::NAN).unwrap_err();
        assert!(matches!(err, AiError::NonFinite("dt")));
        let err = t.tick(&mut b, -1.0).unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        // deep nesting but within limit is ok; beyond limit rejected
        let mut node = BtNode::action(Action::SetBool {
            key: "k".to_owned(),
            value: true,
        });
        for _ in 0..MAX_BT_DEPTH {
            node = BtNode::invert(node);
        }
        // depth becomes MAX_BT_DEPTH+1 => should fail
        let err = BehaviorTree::new(node).unwrap_err();
        assert!(matches!(err, AiError::TooDeep { .. }));

        // separation with many neighbors
        let neighbors = vec![[0.1, 0.0]; 1000];
        let v = separation([0.0, 0.0], &neighbors, 1.0).unwrap();
        assert!(v[0].is_finite() && v[1].is_finite());
    }

    #[test]
    fn blackboard_path_set_get_validate() {
        let mut b = Blackboard::new();
        let path = vec![[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]];
        b.set_path("path", path.clone()).unwrap();
        assert_eq!(b.get_path("path").unwrap(), path.as_slice());
        assert_eq!(b.get("path").unwrap().type_name(), "path");

        let err = b.get_path("missing").unwrap_err();
        assert!(matches!(err, AiError::MissingKey(_)));
        b.set("not_path", AiValue::Bool(true)).unwrap();
        let err = b.get_path("not_path").unwrap_err();
        assert!(matches!(
            err,
            AiError::TypeMismatch {
                expected: "path",
                ..
            }
        ));

        let err = b.set_path("bad", vec![[0.0, f32::NAN]]).unwrap_err();
        assert!(matches!(err, AiError::NonFinite("blackboard path point")));

        let err = b.set_path("bad", vec![[f32::INFINITY, 0.0]]).unwrap_err();
        assert!(matches!(err, AiError::NonFinite("blackboard path point")));

        let too_many = vec![[0.0, 0.0]; MAX_PATH_POINTS + 1];
        let err = b.set_path("too_many", too_many).unwrap_err();
        assert!(matches!(err, AiError::LimitExceeded(_)));
    }

    #[test]
    fn follow_path_bt_advances_waypoints_and_succeeds() {
        let mut bb = Blackboard::new();
        bb.set_path("path", vec![[1.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
            .unwrap();
        bb.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();

        let mut tree = BehaviorTree::new(BtNode::follow_path_action(
            "path", "pos", "vel", 1.0, 0.05, 0.05,
        ))
        .unwrap();

        let s1 = tree.tick(&mut bb, 0.5).unwrap();
        assert_eq!(s1, BtStatus::Running);
        let pos1 = bb.get_vec2("pos").unwrap();
        let vel1 = bb.get_vec2("vel").unwrap();
        assert!(pos1[0] > 0.0);
        assert!((pos1[1]).abs() < 1e-5);
        assert!(vel1[0] > 0.0);
        assert!(vel1[1].abs() < 1e-5);

        let mut last = BtStatus::Running;
        for _ in 0..20 {
            last = tree.tick(&mut bb, 0.5).unwrap();
            let p = bb.get_vec2("pos").unwrap();
            let v = bb.get_vec2("vel").unwrap();
            assert!(p[0].is_finite() && p[1].is_finite());
            assert!(v[0].is_finite() && v[1].is_finite());
            if last == BtStatus::Success {
                break;
            }
        }
        assert_eq!(last, BtStatus::Success);
        let pos = bb.get_vec2("pos").unwrap();
        let vel = bb.get_vec2("vel").unwrap();
        assert!((pos[0] - 2.0).abs() < 0.1);
        assert!((pos[1] - 1.0).abs() < 0.1);
        assert_eq!(vel, [0.0, 0.0]);

        // Path is kept (documented contract), node can run again from start.
        let s_again = tree.tick(&mut bb, 0.5).unwrap();
        assert_eq!(s_again, BtStatus::Success);
    }

    #[test]
    fn follow_path_bt_empty_path_fails_and_resets_velocity() {
        let mut bb = Blackboard::new();
        bb.set_path("path", Vec::new()).unwrap();
        bb.set("pos", AiValue::Vec2([1.0, 2.0])).unwrap();
        let mut tree = BehaviorTree::new(BtNode::follow_path_action(
            "path", "pos", "vel", 1.0, 0.1, 0.1,
        ))
        .unwrap();
        let status = tree.tick(&mut bb, 0.1).unwrap();
        assert_eq!(status, BtStatus::Failure);
        assert_eq!(bb.get_vec2("vel").unwrap(), [0.0, 0.0]);
        assert_eq!(bb.get_vec2("pos").unwrap(), [1.0, 2.0]);
    }

    #[test]
    fn follow_path_bt_missing_key_wrong_type_and_nan() {
        let mut bb = Blackboard::new();
        bb.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        let mut tree = BehaviorTree::new(BtNode::follow_path_action(
            "path", "pos", "vel", 1.0, 0.1, 0.1,
        ))
        .unwrap();
        let err = tree.tick(&mut bb, 0.1).unwrap_err();
        assert!(matches!(err, AiError::MissingKey(_)));

        bb.set("path", AiValue::Int(1)).unwrap();
        let err = tree.tick(&mut bb, 0.1).unwrap_err();
        assert!(matches!(err, AiError::TypeMismatch { .. }));

        // Wrong position type.
        bb.set_path("path", vec![[1.0, 0.0]]).unwrap();
        bb.set("pos", AiValue::Int(7)).unwrap();
        let err = tree.tick(&mut bb, 0.1).unwrap_err();
        assert!(matches!(err, AiError::TypeMismatch { .. }));

        // NaN runtime parameter on manually constructed node.
        bb.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        let mut bad = BtNode::FollowPath {
            path_key: "path".to_owned(),
            position_key: "pos".to_owned(),
            velocity_key: "vel".to_owned(),
            max_speed: 1.0,
            arrival_radius: f32::NAN,
            waypoint_radius: 0.1,
            waypoint_index: 0,
        };
        let err = bad.tick(&mut bb, 0.1).unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));
    }

    #[test]
    fn follow_path_bt_validate_errors() {
        let err = BehaviorTree::new(BtNode::follow_path_action("", "pos", "vel", 1.0, 0.1, 0.1))
            .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = BehaviorTree::new(BtNode::follow_path_action("p", "", "vel", 1.0, 0.1, 0.1))
            .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = BehaviorTree::new(BtNode::follow_path_action("p", "pos", "", 1.0, 0.1, 0.1))
            .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = BehaviorTree::new(BtNode::follow_path_action("p", "pos", "vel", 0.0, 0.1, 0.1))
            .unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));

        let err = BehaviorTree::new(BtNode::follow_path_action(
            "p", "pos", "vel", -1.0, 0.1, 0.1,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));

        let err = BehaviorTree::new(BtNode::follow_path_action(
            "p",
            "pos",
            "vel",
            f32::NAN,
            0.1,
            0.1,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));

        let err = BehaviorTree::new(BtNode::follow_path_action(
            "p", "pos", "vel", 1.0, -0.1, 0.1,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));

        let err = BehaviorTree::new(BtNode::follow_path_action("p", "pos", "vel", 1.0, 0.1, 0.0))
            .unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));

        let err = BehaviorTree::new(BtNode::follow_path_action(
            "p",
            "pos",
            "vel",
            1.0,
            0.1,
            f32::INFINITY,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));

        let long_key = "k".repeat(MAX_BLACKBOARD_KEY_LEN + 1);
        let err = BehaviorTree::new(BtNode::follow_path_action(
            long_key, "pos", "vel", 1.0, 0.1, 0.1,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::LimitExceeded(_)));
    }

    #[test]
    fn follow_path_bt_with_sequence_and_cooldown_deterministic() {
        let build = || {
            let mut bb = Blackboard::new();
            bb.set_path("path", vec![[1.0, 0.0], [2.0, 0.0]]).unwrap();
            bb.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();
            bb.set("done", AiValue::Bool(false)).unwrap();
            let tree = BehaviorTree::new(BtNode::sequence(vec![
                BtNode::cooldown(
                    BtNode::follow_path_action("path", "pos", "vel", 1.0, 0.05, 0.05),
                    0.0,
                ),
                BtNode::action(Action::SetBool {
                    key: "done".to_owned(),
                    value: true,
                }),
            ]))
            .unwrap();
            (bb, tree)
        };

        let (mut bb1, mut t1) = build();
        let (mut bb2, mut t2) = build();
        let mut last1 = BtStatus::Running;
        for _ in 0..10 {
            last1 = t1.tick(&mut bb1, 0.5).unwrap();
            let last2 = t2.tick(&mut bb2, 0.5).unwrap();
            assert_eq!(last1, last2);
            assert_eq!(bb1, bb2);
        }
        assert_eq!(last1, BtStatus::Success);
        assert!(bb1.get_bool("done").unwrap());
        assert_eq!(bb1.get_vec2("vel").unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn follow_path_bt_large_dt_and_large_path_finite() {
        let mut bb = Blackboard::new();
        let mut path: Vec<[f32; 2]> = Vec::with_capacity(1024);
        for i in 0..1024 {
            path.push([i as f32, (i % 2) as f32]);
        }
        bb.set_path("path", path).unwrap();
        bb.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        let mut tree = BehaviorTree::new(BtNode::follow_path_action(
            "path", "pos", "vel", 10.0, 0.1, 0.1,
        ))
        .unwrap();
        let mut status = BtStatus::Running;
        for _ in 0..2048 {
            status = tree.tick(&mut bb, 10.0).unwrap();
            let p = bb.get_vec2("pos").unwrap();
            let v = bb.get_vec2("vel").unwrap();
            assert!(p[0].is_finite() && p[1].is_finite());
            assert!(v[0].is_finite() && v[1].is_finite());
            if status == BtStatus::Success {
                break;
            }
        }
        assert_eq!(status, BtStatus::Success);
        let pos = bb.get_vec2("pos").unwrap();
        assert!((pos[0] - 1023.0).abs() < 1.0);
    }

    #[test]
    fn follow_path_bt_nan_speed_rejected_at_runtime_for_manual_node() {
        let mut bb = Blackboard::new();
        bb.set_path("path", vec![[1.0, 0.0]]).unwrap();
        bb.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        let mut node = BtNode::FollowPath {
            path_key: "path".to_owned(),
            position_key: "pos".to_owned(),
            velocity_key: "vel".to_owned(),
            max_speed: f32::NAN,
            arrival_radius: 0.1,
            waypoint_radius: 0.1,
            waypoint_index: 0,
        };
        let err = node.tick(&mut bb, 0.1).unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));
    }

    fn stimulus(id: u64, position: [f32; 2]) -> Stimulus {
        Stimulus {
            id,
            kind: 1,
            position,
            strength: 1.0,
            radius: 0.0,
        }
    }

    #[test]
    fn perception_range_fov_and_sorting() {
        let perception = Perception::new(PerceptionConfig {
            max_range: 10.0,
            half_fov_deg: 45.0,
            max_targets: 10,
        })
        .unwrap();
        let observer = Observer {
            position: [0.0, 0.0],
            facing: [1.0, 0.0],
        };
        let stimuli = vec![
            stimulus(2, [5.0, 1.0]),
            stimulus(1, [5.0, 0.0]),
            stimulus(3, [5.0, 0.0]),
            stimulus(4, [5.0, 5.1]),
            stimulus(5, [20.0, 0.0]),
        ];
        let seen = perception.sense(observer, &stimuli).unwrap();
        let ids: Vec<u64> = seen.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![1, 3, 2]);
        assert!(seen.iter().all(|t| t.visible));
        assert!(seen[0].distance <= seen[1].distance);
    }

    #[test]
    fn perception_zero_facing_is_omnidirectional() {
        let perception = Perception::new(PerceptionConfig {
            max_range: 5.0,
            half_fov_deg: 30.0,
            max_targets: 10,
        })
        .unwrap();
        let observer = Observer {
            position: [0.0, 0.0],
            facing: [0.0, 0.0],
        };
        let stimuli = vec![stimulus(1, [0.0, 1.0]), stimulus(2, [-1.0, 0.0])];
        let seen = perception.sense(observer, &stimuli).unwrap();
        assert_eq!(seen.len(), 2);
    }

    #[test]
    fn perception_los_with_navgrid() {
        let nav = NavGrid::from_ascii_rows(
            crate::navgrid::NavGridConfig {
                origin: NavPoint::new(0.0, 0.0),
                cell_size: 1.0,
                width: 5,
                height: 3,
            },
            ".....\n.###.\n.....",
        )
        .unwrap();
        let perception = Perception::new(PerceptionConfig {
            max_range: 10.0,
            half_fov_deg: 180.0,
            max_targets: 10,
        })
        .unwrap();
        let observer = Observer {
            position: [0.5, 0.5], // cell (0,0)
            facing: [0.0, 0.0],
        };
        let stimuli = vec![
            stimulus(1, [4.5, 2.5]), // (4,2) visible along open top/bottom corridor route? no, middle row blocks
            stimulus(2, [4.5, 0.5]), // (4,0) same open row
            stimulus(3, [2.5, 1.5]), // (2,1) blocked cell
        ];
        let seen = perception
            .sense_with_grid(observer, &stimuli, Some(&nav))
            .unwrap();
        let ids: Vec<u64> = seen.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![2]);
    }

    #[test]
    fn perception_validation_errors() {
        let err = Perception::new(PerceptionConfig {
            max_range: -1.0,
            half_fov_deg: 30.0,
            max_targets: 1,
        })
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = Perception::new(PerceptionConfig {
            max_range: 1.0,
            half_fov_deg: 181.0,
            max_targets: 1,
        })
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = Perception::new(PerceptionConfig {
            max_range: f32::NAN,
            half_fov_deg: 30.0,
            max_targets: 1,
        })
        .unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));

        let p = Perception::new(PerceptionConfig {
            max_range: 10.0,
            half_fov_deg: 90.0,
            max_targets: 1,
        })
        .unwrap();
        let bad_obs = Observer {
            position: [f32::INFINITY, 0.0],
            facing: [1.0, 0.0],
        };
        let err = p.sense(bad_obs, &[]).unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));

        let bad_stim = Stimulus {
            id: 1,
            kind: 0,
            position: [0.0, 0.0],
            strength: -1.0,
            radius: 0.0,
        };
        let obs = Observer {
            position: [0.0, 0.0],
            facing: [1.0, 0.0],
        };
        let err = p.sense(obs, &[bad_stim]).unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));
    }

    #[test]
    fn perception_limits_and_determinism() {
        let perception = Perception::new(PerceptionConfig {
            max_range: 100.0,
            half_fov_deg: 180.0,
            max_targets: 2,
        })
        .unwrap();
        let observer = Observer {
            position: [0.0, 0.0],
            facing: [0.0, 0.0],
        };
        let stimuli = vec![
            stimulus(10, [3.0, 0.0]),
            stimulus(2, [1.0, 0.0]),
            stimulus(3, [2.0, 0.0]),
        ];
        let a = perception.sense(observer, &stimuli).unwrap();
        let b = perception.sense(observer, &stimuli).unwrap();
        assert_eq!(a, b);
        let ids: Vec<u64> = a.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![2, 3]);

        let too_many = vec![stimulus(0, [0.0, 0.0]); MAX_PERCEPTION_STIMULI + 1];
        let err = perception.sense(observer, &too_many).unwrap_err();
        assert!(matches!(err, AiError::LimitExceeded(_)));
    }

    #[test]
    fn perception_memory_remember_decay_and_limit() {
        let mut mem = PerceptionMemory::new(2, 1.0).unwrap();
        let t1 = PerceivedTarget {
            id: 1,
            kind: 0,
            position: [1.0, 0.0],
            distance: 1.0,
            strength: 1.0,
            visible: true,
        };
        let t2 = PerceivedTarget {
            id: 2,
            kind: 0,
            position: [2.0, 0.0],
            distance: 2.0,
            strength: 1.0,
            visible: true,
        };
        let t3 = PerceivedTarget {
            id: 3,
            kind: 0,
            position: [0.5, 0.0],
            distance: 0.5,
            strength: 1.0,
            visible: true,
        };
        mem.remember(t1, 0.0).unwrap();
        mem.remember(t2, 0.0).unwrap();
        mem.remember(t3, 0.0).unwrap();
        assert_eq!(mem.len(), 2);
        assert!(mem.records().contains_key(&3));

        let removed = mem.prune(10.0).unwrap();
        assert_eq!(removed, 2);
        assert!(mem.is_empty());

        let err = PerceptionMemory::new(0, 1.0).unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));
        let err = PerceptionMemory::new(1, f32::NAN).unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));
    }

    #[test]
    fn utility_scores_selects_and_tie_breaks() {
        let mut bb = Blackboard::new();
        bb.set("hp", AiValue::Float(0.2)).unwrap();
        bb.set("enemy", AiValue::Bool(true)).unwrap();
        let brain = UtilityBrain::new(vec![
            UtilityAction {
                name: "heal".to_owned(),
                base_score: 1.0,
                considerations: vec![UtilityConsideration {
                    key: "hp".to_owned(),
                    curve: vec![[0.0, 1.0], [1.0, 0.0]],
                    weight: 1.0,
                    invert: false,
                }],
            },
            UtilityAction {
                name: "attack".to_owned(),
                base_score: 0.5,
                considerations: vec![UtilityConsideration {
                    key: "enemy".to_owned(),
                    curve: vec![[0.0, 0.0], [1.0, 1.0]],
                    weight: 1.0,
                    invert: false,
                }],
            },
        ])
        .unwrap();
        let scores = brain.evaluate(&bb).unwrap();
        assert_eq!(scores.len(), 2);
        assert!(scores[0].score > scores[1].score);
        let selected = brain.select(&bb).unwrap();
        assert_eq!(selected.name, "heal");

        let mut bb2 = Blackboard::new();
        bb2.set("x", AiValue::Float(1.0)).unwrap();
        let brain2 = UtilityBrain::new(vec![
            UtilityAction {
                name: "b".to_owned(),
                base_score: 1.0,
                considerations: vec![UtilityConsideration {
                    key: "x".to_owned(),
                    curve: vec![[0.0, 1.0], [1.0, 1.0]],
                    weight: 1.0,
                    invert: false,
                }],
            },
            UtilityAction {
                name: "a".to_owned(),
                base_score: 1.0,
                considerations: vec![UtilityConsideration {
                    key: "x".to_owned(),
                    curve: vec![[0.0, 1.0], [1.0, 1.0]],
                    weight: 1.0,
                    invert: false,
                }],
            },
        ])
        .unwrap();
        let s = brain2.select(&bb2).unwrap();
        assert_eq!(s.action_index, 0);
    }

    #[test]
    fn utility_curve_clamp_invert_and_missing_key() {
        let mut bb = Blackboard::new();
        bb.set("v", AiValue::Float(2.0)).unwrap();
        let brain = UtilityBrain::new(vec![UtilityAction {
            name: "a".to_owned(),
            base_score: 1.0,
            considerations: vec![UtilityConsideration {
                key: "v".to_owned(),
                curve: vec![[0.0, 0.0], [1.0, 1.0]],
                weight: 1.0,
                invert: true,
            }],
        }])
        .unwrap();
        let s = brain.select(&bb).unwrap();
        assert_eq!(s.score, 0.0);

        let brain_missing = UtilityBrain::new(vec![UtilityAction {
            name: "a".to_owned(),
            base_score: 1.0,
            considerations: vec![UtilityConsideration {
                key: "missing".to_owned(),
                curve: vec![[0.0, 0.0], [1.0, 1.0]],
                weight: 1.0,
                invert: false,
            }],
        }])
        .unwrap();
        let err = brain_missing.select(&bb).unwrap_err();
        assert!(matches!(err, AiError::MissingKey(_)));
    }

    #[test]
    fn utility_validation_errors_and_limits() {
        let err = UtilityBrain::new(vec![]).unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = UtilityBrain::new(vec![UtilityAction {
            name: String::new(),
            base_score: 1.0,
            considerations: vec![],
        }])
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = UtilityBrain::new(vec![UtilityAction {
            name: "a".to_owned(),
            base_score: 2.0,
            considerations: vec![],
        }])
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = UtilityBrain::new(vec![UtilityAction {
            name: "a".to_owned(),
            base_score: 1.0,
            considerations: vec![UtilityConsideration {
                key: "x".to_owned(),
                curve: vec![[0.0, 0.0]],
                weight: 1.0,
                invert: false,
            }],
        }])
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = UtilityBrain::new(vec![UtilityAction {
            name: "a".to_owned(),
            base_score: 1.0,
            considerations: vec![UtilityConsideration {
                key: "x".to_owned(),
                curve: vec![[1.0, 0.0], [0.0, 1.0]],
                weight: 1.0,
                invert: false,
            }],
        }])
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let err = UtilityBrain::new(vec![UtilityAction {
            name: "a".to_owned(),
            base_score: 1.0,
            considerations: vec![UtilityConsideration {
                key: "x".to_owned(),
                curve: vec![[0.0, f32::NAN], [1.0, 1.0]],
                weight: 1.0,
                invert: false,
            }],
        }])
        .unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));
    }

    #[test]
    fn utility_apply_to_blackboard_and_determinism() {
        let mut bb = Blackboard::new();
        bb.set("score", AiValue::Float(0.75)).unwrap();
        let brain = UtilityBrain::new(vec![
            UtilityAction {
                name: "low".to_owned(),
                base_score: 1.0,
                considerations: vec![UtilityConsideration {
                    key: "score".to_owned(),
                    curve: vec![[0.0, 1.0], [1.0, 0.0]],
                    weight: 1.0,
                    invert: false,
                }],
            },
            UtilityAction {
                name: "high".to_owned(),
                base_score: 1.0,
                considerations: vec![UtilityConsideration {
                    key: "score".to_owned(),
                    curve: vec![[0.0, 0.0], [1.0, 1.0]],
                    weight: 1.0,
                    invert: false,
                }],
            },
        ])
        .unwrap();
        let a = brain
            .select_to_blackboard(&mut bb, "selected", Some("selected_score"))
            .unwrap();
        let b = brain.select_from_context(&bb).unwrap();
        assert_eq!(a, b);
        assert_eq!(bb.get_int("selected").unwrap(), 1);
        assert!((bb.get_float("selected_score").unwrap() - a.score).abs() < 0.0001);
    }

    fn make_stimulus(id: u64, position: [f32; 2]) -> Stimulus {
        Stimulus {
            id,
            kind: 0,
            position,
            strength: 1.0,
            radius: 0.0,
        }
    }

    fn sample_utility_brain() -> UtilityBrain {
        let brain = UtilityBrain::new(vec![
            UtilityAction {
                name: "heal".to_owned(),
                base_score: 1.0,
                considerations: vec![UtilityConsideration {
                    key: "hp".to_owned(),
                    curve: vec![[0.0, 1.0], [1.0, 0.0]],
                    weight: 1.0,
                    invert: false,
                }],
            },
            UtilityAction {
                name: "attack".to_owned(),
                base_score: 1.0,
                considerations: vec![UtilityConsideration {
                    key: "enemy_visible".to_owned(),
                    curve: vec![[0.0, 0.0], [1.0, 1.0]],
                    weight: 1.0,
                    invert: false,
                }],
            },
        ]);
        match brain {
            Ok(v) => v,
            Err(err) => panic!("test brain must be valid: {err}"),
        }
    }

    #[test]
    fn blackboard_stimuli_set_get_validate() {
        let mut b = Blackboard::new();
        let stimuli = vec![make_stimulus(1, [1.0, 2.0]), make_stimulus(2, [3.0, 4.0])];
        b.set_stimuli("stim", stimuli.clone()).unwrap();
        assert_eq!(b.get_stimuli("stim").unwrap(), stimuli.as_slice());
        assert_eq!(b.get("stim").unwrap().type_name(), "stimuli");

        let err = b.get_stimuli("missing").unwrap_err();
        assert!(matches!(err, AiError::MissingKey(_)));
        b.set("not_stim", AiValue::Bool(true)).unwrap();
        let err = b.get_stimuli("not_stim").unwrap_err();
        assert!(matches!(
            err,
            AiError::TypeMismatch {
                expected: "stimuli",
                ..
            }
        ));

        let bad = vec![Stimulus {
            id: 1,
            kind: 0,
            position: [f32::NAN, 0.0],
            strength: 1.0,
            radius: 0.0,
        }];
        let err = b.set_stimuli("bad", bad).unwrap_err();
        assert!(matches!(err, AiError::NonFinite(_)));

        let too_many = vec![make_stimulus(0, [0.0, 0.0]); MAX_PERCEPTION_STIMULI + 1];
        let err = b.set_stimuli("too_many", too_many).unwrap_err();
        assert!(matches!(err, AiError::LimitExceeded(_)));
    }

    #[test]
    fn utility_select_node_writes_index_and_score() {
        let mut bb = Blackboard::new();
        bb.set("hp", AiValue::Float(0.1)).unwrap();
        bb.set("enemy_visible", AiValue::Float(0.0)).unwrap();
        let mut tree = BehaviorTree::new(BtNode::utility_select(
            sample_utility_brain(),
            "selected_action",
            Some("selected_score".to_owned()),
            UtilitySelectFallback::Failure,
        ))
        .unwrap();

        let status = tree.tick(&mut bb, 0.0).unwrap();
        assert_eq!(status, BtStatus::Success);
        assert_eq!(bb.get_int("selected_action").unwrap(), 0);
        let score = bb.get_float("selected_score").unwrap();
        assert!(score > 0.8);

        bb.set("hp", AiValue::Float(0.9)).unwrap();
        bb.set("enemy_visible", AiValue::Float(1.0)).unwrap();
        let status = tree.tick(&mut bb, 0.0).unwrap();
        assert_eq!(status, BtStatus::Success);
        assert_eq!(bb.get_int("selected_action").unwrap(), 1);
    }

    #[test]
    fn utility_select_runtime_errors_and_fallback() {
        let brain = sample_utility_brain();
        let mut bb = Blackboard::new();
        bb.set("enemy_visible", AiValue::Bool(true)).unwrap();
        let mut tree = BehaviorTree::new(BtNode::utility_select(
            brain.clone(),
            "sel",
            Some("score".to_owned()),
            UtilitySelectFallback::Failure,
        ))
        .unwrap();
        let err = tree.tick(&mut bb, 0.0).unwrap_err();
        assert!(matches!(err, AiError::MissingKey(_)));

        bb.set("hp", AiValue::Vec2([1.0, 0.0])).unwrap();
        let err = tree.tick(&mut bb, 0.0).unwrap_err();
        assert!(matches!(err, AiError::TypeMismatch { .. }));

        let err = BehaviorTree::new(BtNode::utility_select(
            brain,
            "sel",
            Some("sel".to_owned()),
            UtilitySelectFallback::Success,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));
    }

    #[test]
    fn perceive_any_detects_target_and_writes_outputs() {
        let mut bb = Blackboard::new();
        bb.set("observer_pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        bb.set("observer_facing", AiValue::Vec2([1.0, 0.0]))
            .unwrap();
        bb.set_stimuli(
            "stimuli",
            vec![
                make_stimulus(10, [2.0, 0.0]),
                make_stimulus(2, [1.0, 0.0]),
                make_stimulus(99, [-1.0, 0.0]),
            ],
        )
        .unwrap();

        let config = PerceptionConfig {
            max_range: 5.0,
            half_fov_deg: 45.0,
            max_targets: 8,
        };
        let mut tree = BehaviorTree::new(BtNode::perceive_any(
            config,
            "observer_pos",
            "observer_facing",
            "stimuli",
            "seen_count",
            Some("seen_id".to_owned()),
            Some("seen_pos".to_owned()),
        ))
        .unwrap();

        let status = tree.tick(&mut bb, 0.0).unwrap();
        assert_eq!(status, BtStatus::Success);
        assert_eq!(bb.get_int("seen_count").unwrap(), 2);
        assert_eq!(bb.get_int("seen_id").unwrap(), 2);
        assert_eq!(bb.get_vec2("seen_pos").unwrap(), [1.0, 0.0]);
    }

    #[test]
    fn perceive_any_fov_and_missing_type_errors() {
        let mut bb = Blackboard::new();
        bb.set("observer_pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        bb.set("observer_facing", AiValue::Vec2([1.0, 0.0]))
            .unwrap();
        bb.set_stimuli("stimuli", vec![make_stimulus(1, [-1.0, 0.0])])
            .unwrap();
        let config = PerceptionConfig {
            max_range: 5.0,
            half_fov_deg: 30.0,
            max_targets: 4,
        };
        let mut tree = BehaviorTree::new(BtNode::perceive_any(
            config,
            "observer_pos",
            "observer_facing",
            "stimuli",
            "seen_count",
            None,
            None,
        ))
        .unwrap();
        let status = tree.tick(&mut bb, 0.0).unwrap();
        assert_eq!(status, BtStatus::Failure);
        assert_eq!(bb.get_int("seen_count").unwrap(), 0);

        let mut bad = Blackboard::new();
        bad.set("observer_pos", AiValue::Bool(true)).unwrap();
        bad.set("observer_facing", AiValue::Vec2([1.0, 0.0]))
            .unwrap();
        bad.set_stimuli("stimuli", vec![make_stimulus(1, [1.0, 0.0])])
            .unwrap();
        let err = tree.tick(&mut bad, 0.0).unwrap_err();
        assert!(matches!(err, AiError::TypeMismatch { .. }));

        let mut missing = Blackboard::new();
        missing
            .set("observer_pos", AiValue::Vec2([0.0, 0.0]))
            .unwrap();
        missing
            .set("observer_facing", AiValue::Vec2([1.0, 0.0]))
            .unwrap();
        let err = tree.tick(&mut missing, 0.0).unwrap_err();
        assert!(matches!(err, AiError::MissingKey(_)));
    }

    #[test]
    fn perceive_any_validation_rejects_bad_config_and_duplicate_keys() {
        let bad_cfg = PerceptionConfig {
            max_range: -1.0,
            half_fov_deg: 30.0,
            max_targets: 1,
        };
        let err = BehaviorTree::new(BtNode::perceive_any(
            bad_cfg, "pos", "facing", "stim", "count", None, None,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidParameter(_)));

        let ok_cfg = PerceptionConfig {
            max_range: 10.0,
            half_fov_deg: 45.0,
            max_targets: 4,
        };
        let err = BehaviorTree::new(BtNode::perceive_any(
            ok_cfg, "pos", "pos", "stim", "count", None, None,
        ))
        .unwrap_err();
        assert!(matches!(err, AiError::InvalidTree(_)));
    }

    #[test]
    fn sequence_perceive_utility_follow_path_combination() {
        let mut bb = Blackboard::new();
        bb.set("observer_pos", AiValue::Vec2([0.0, 0.0])).unwrap();
        bb.set("observer_facing", AiValue::Vec2([1.0, 0.0]))
            .unwrap();
        bb.set_stimuli("stimuli", vec![make_stimulus(7, [2.0, 0.0])])
            .unwrap();
        bb.set("hp", AiValue::Float(1.0)).unwrap();
        bb.set("enemy_visible", AiValue::Float(0.0)).unwrap();
        bb.set_path("path", vec![[1.0, 0.0], [2.0, 0.0]]).unwrap();
        bb.set("pos", AiValue::Vec2([0.0, 0.0])).unwrap();

        let mut tree = BehaviorTree::new(BtNode::sequence(vec![
            BtNode::perceive_any(
                PerceptionConfig {
                    max_range: 5.0,
                    half_fov_deg: 60.0,
                    max_targets: 4,
                },
                "observer_pos",
                "observer_facing",
                "stimuli",
                "seen_count",
                Some("seen_id".to_owned()),
                Some("seen_pos".to_owned()),
            ),
            BtNode::action(Action::SetFloat {
                key: "enemy_visible".to_owned(),
                value: 1.0,
            }),
            BtNode::utility_select(
                sample_utility_brain(),
                "selected_action",
                Some("selected_score".to_owned()),
                UtilitySelectFallback::Failure,
            ),
            BtNode::follow_path_action("path", "pos", "vel", 1.0, 0.05, 0.05),
        ]))
        .unwrap();

        let mut status = BtStatus::Running;
        for _ in 0..20 {
            status = tree.tick(&mut bb, 0.5).unwrap();
            if status == BtStatus::Success {
                break;
            }
            assert_eq!(status, BtStatus::Running);
        }
        assert_eq!(status, BtStatus::Success);
        assert_eq!(bb.get_int("seen_count").unwrap(), 1);
        assert_eq!(bb.get_int("seen_id").unwrap(), 7);
        assert_eq!(bb.get_int("selected_action").unwrap(), 1);
        let pos = bb.get_vec2("pos").unwrap();
        assert!((pos[0] - 2.0).abs() < 0.1);
        assert!(pos[1].abs() < 0.1);
        assert_eq!(bb.get_vec2("vel").unwrap(), [0.0, 0.0]);
    }

    #[test]
    fn utility_and_perception_determinism() {
        let build = || {
            let mut bb = Blackboard::new();
            bb.set("observer_pos", AiValue::Vec2([0.0, 0.0])).unwrap();
            bb.set("observer_facing", AiValue::Vec2([1.0, 0.0]))
                .unwrap();
            bb.set_stimuli(
                "stimuli",
                vec![make_stimulus(3, [2.0, 0.0]), make_stimulus(2, [1.0, 0.0])],
            )
            .unwrap();
            bb.set("hp", AiValue::Float(0.2)).unwrap();
            bb.set("enemy_visible", AiValue::Float(1.0)).unwrap();
            let tree = BehaviorTree::new(BtNode::sequence(vec![
                BtNode::perceive_any(
                    PerceptionConfig {
                        max_range: 10.0,
                        half_fov_deg: 90.0,
                        max_targets: 8,
                    },
                    "observer_pos",
                    "observer_facing",
                    "stimuli",
                    "seen_count",
                    Some("seen_id".to_owned()),
                    Some("seen_pos".to_owned()),
                ),
                BtNode::utility_select(
                    sample_utility_brain(),
                    "selected_action",
                    Some("selected_score".to_owned()),
                    UtilitySelectFallback::Failure,
                ),
            ]))
            .unwrap();
            (bb, tree)
        };

        let (mut bb1, mut t1) = build();
        let (mut bb2, mut t2) = build();
        let s1 = t1.tick(&mut bb1, 0.0).unwrap();
        let s2 = t2.tick(&mut bb2, 0.0).unwrap();
        assert_eq!(s1, s2);
        assert_eq!(
            bb1.get_int("seen_count").unwrap(),
            bb2.get_int("seen_count").unwrap()
        );
        assert_eq!(
            bb1.get_int("seen_id").unwrap(),
            bb2.get_int("seen_id").unwrap()
        );
        assert_eq!(
            bb1.get_int("selected_action").unwrap(),
            bb2.get_int("selected_action").unwrap()
        );
        assert_eq!(
            bb1.get_float("selected_score").unwrap().to_bits(),
            bb2.get_float("selected_score").unwrap().to_bits()
        );
    }
}
