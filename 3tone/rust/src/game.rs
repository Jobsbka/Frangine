//! Backend-independent scene and game-object model for the game-layer migration.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::input::{InputBackend, InputSnapshot, InputState};
use crate::json::{self, JsonError, Value as JsonValue};
use crate::ogon::{
    OgonDocument, OgonError, OgonLimits, OgonMetadata, OgonNode, OgonParseOptions, OgonValue,
    OGON_VERSION,
};
use crate::profile::FrameProfiler;
use crate::render::Renderer;

const GAME_SCENE_OGON_FORMAT: &str = "3tone.game.scene";
const GAME_SCENE_OGON_SCHEMA: &str = "1";
const GAME_SAVE_OGON_FORMAT: &str = "3tone.game.save";
const GAME_SAVE_OGON_SCHEMA: &str = "1";
const OGON_NODE_OBJECT_TYPE: &str = "GameObject";
const OGON_NODE_OBJECT_PREFIX: &str = "o";
const OGON_NODE_SAVE_TYPE: &str = "PlaytestState";
const OGON_NODE_SAVE_ID: &str = "save";

const MAX_SCENE_OBJECTS: usize = 100_000;
const MAX_SCENE_NAME_BYTES: usize = 1024;
const MAX_OGON_BYTES: usize = 16 * 1024 * 1024;
const MAX_PLAYTEST_STEPS: u64 = 10_000_000;
const MAX_PLAYTEST_ELAPSED_SECONDS: f64 = 31_536_000.0; // one year in seconds
const MAX_FIXED_DT_SECONDS: f32 = 1.0;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn ogon_limits_for_game() -> OgonLimits {
    OgonLimits {
        max_input_bytes: MAX_OGON_BYTES,
        // One Scene meta node, up to MAX_SCENE_OBJECTS objects, and one save node.
        max_nodes: MAX_SCENE_OBJECTS.saturating_add(2),
        ..OgonLimits::default()
    }
}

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
/// Named scene entity with a 2D transform, active flag, and optional linear velocity.
///
/// `velocity` is additive playtest state (default zero). Existing JSON scenes without
/// a velocity field load with zero velocity.
pub struct GameObject {
    id: EntityId,
    name: String,
    transform: Transform2D,
    active: bool,
    velocity: Vec2,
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
    #[must_use]
    /// Return the linear velocity in scene units per second.
    pub const fn velocity(&self) -> Vec2 {
        self.velocity
    }
    /// Replace the linear velocity.
    pub fn set_velocity(&mut self, velocity: Vec2) {
        self.velocity = velocity;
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
    /// OGON parsing/serialization failed.
    Ogon(String),
    /// OGON document structure/metadata is invalid.
    InvalidOgon(String),
    /// Unsupported OGON format identifier.
    UnsupportedOgonFormat(String),
    /// Unsupported OGON schema version.
    UnsupportedOgonSchema(String),
    /// Scene exceeded a configured limit.
    LimitExceeded(String),
    /// Name/identifier/value is invalid.
    InvalidData(String),
    /// File I/O failed.
    Io(String),
}
impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdExhausted => f.write_str("scene error: entity id space exhausted"),
            Self::InvalidDeltaTime => f.write_str("scene error: invalid delta time"),
            Self::UnsupportedSchema(version) => {
                write!(f, "scene error: unsupported schema version {version}")
            }
            Self::Serialization(message) => write!(f, "scene error: serialization: {message}"),
            Self::Ogon(message) => write!(f, "scene error: ogon: {message}"),
            Self::InvalidOgon(message) => write!(f, "scene error: invalid ogon: {message}"),
            Self::UnsupportedOgonFormat(format) => {
                write!(f, "scene error: unsupported ogon format '{format}'")
            }
            Self::UnsupportedOgonSchema(schema) => {
                write!(f, "scene error: unsupported ogon schema '{schema}'")
            }
            Self::LimitExceeded(message) => write!(f, "scene error: limit exceeded: {message}"),
            Self::InvalidData(message) => write!(f, "scene error: invalid data: {message}"),
            Self::Io(message) => write!(f, "scene error: io: {message}"),
        }
    }
}
impl std::error::Error for SceneError {}

impl From<OgonError> for SceneError {
    fn from(error: OgonError) -> Self {
        match &error {
            OgonError::Limit { .. } => Self::LimitExceeded(error.to_string()),
            _ => Self::Ogon(error.to_string()),
        }
    }
}

fn scene_invalid_ogon(message: impl Into<String>) -> SceneError {
    SceneError::InvalidOgon(message.into())
}

fn scene_limit(message: impl Into<String>) -> SceneError {
    SceneError::LimitExceeded(message.into())
}

fn scene_invalid_data(message: impl Into<String>) -> SceneError {
    SceneError::InvalidData(message.into())
}

/// Owns objects and provides deterministic iteration independent of renderer APIs.
#[derive(Clone, Debug, PartialEq)]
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
        let name = name.into();
        validate_object_name(&name)?;
        self.ensure_object_capacity(1)?;
        let id = EntityId(self.next_id);
        self.next_id = self.next_id.checked_add(1).ok_or(SceneError::IdExhausted)?;
        self.objects.insert(
            id,
            GameObject {
                id,
                name,
                transform: Transform2D::default(),
                active: true,
                velocity: Vec2::default(),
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
        self.validate_for_save()?;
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
            let mut velocity = JsonValue::object();
            insert_json(
                &mut velocity,
                "x",
                json_number(f64::from(object.velocity.x))?,
            )?;
            insert_json(
                &mut velocity,
                "y",
                json_number(f64::from(object.velocity.y))?,
            )?;
            insert_json(&mut record, "velocity", velocity)?;
            objects.push(record);
        }
        insert_json(&mut document, "objects", JsonValue::Array(objects))?;
        json::to_string_pretty(&document).map_err(json_scene_error)
    }

    /// Load a scene transactionally: invalid schemas, IDs, transforms, or duplicate
    /// objects leave no partial scene behind.
    pub fn from_json(text: &str) -> Result<Self, SceneError> {
        if text.len() > MAX_OGON_BYTES {
            return Err(scene_limit(format!(
                "scene JSON payload exceeds {MAX_OGON_BYTES} bytes"
            )));
        }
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
        if records.len() > MAX_SCENE_OBJECTS {
            return Err(scene_limit(format!(
                "scene object count {} exceeds {MAX_SCENE_OBJECTS}",
                records.len()
            )));
        }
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
        scene.validate_for_save()?;
        Ok(scene)
    }

    fn ensure_object_capacity(&self, additional: usize) -> Result<(), SceneError> {
        let total = self
            .objects
            .len()
            .checked_add(additional)
            .ok_or_else(|| scene_limit("scene object count overflow"))?;
        if total > MAX_SCENE_OBJECTS {
            return Err(scene_limit(format!(
                "scene object count {total} exceeds {MAX_SCENE_OBJECTS}"
            )));
        }
        Ok(())
    }

    fn validate_for_save(&self) -> Result<(), SceneError> {
        if self.objects.len() > MAX_SCENE_OBJECTS {
            return Err(scene_limit(format!(
                "scene object count {} exceeds {MAX_SCENE_OBJECTS}",
                self.objects.len()
            )));
        }
        let mut maximum_id = 0_u64;
        for (key, object) in &self.objects {
            if key.get() == 0 {
                return Err(scene_invalid_data("scene contains zero object id"));
            }
            if *key != object.id {
                return Err(scene_invalid_data(
                    "scene object map key does not match object id",
                ));
            }
            if i64::try_from(key.get()).is_err() {
                return Err(scene_invalid_data(
                    "scene object id exceeds supported signed 64-bit range",
                ));
            }
            validate_object(object)?;
            maximum_id = maximum_id.max(key.get());
        }
        if self.next_id == 0 || self.next_id <= maximum_id {
            return Err(scene_invalid_data(
                "scene next_id must be non-zero and exceed every object id",
            ));
        }
        if i64::try_from(self.next_id).is_err() {
            return Err(scene_invalid_data(
                "scene next_id exceeds supported signed 64-bit range",
            ));
        }
        Ok(())
    }

    /// Serialize the scene to a strict canonical OGON document.
    ///
    /// Format: `3tone.game.scene`, schema `1`. Objects are emitted in stable
    /// ascending entity-id order. The document contains no edges, data, tables,
    /// templates, or schemas.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, SceneError> {
        self.validate_for_save()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), GAME_SCENE_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), GAME_SCENE_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };

        let mut document = OgonDocument::new();
        document.metadata = metadata;

        let mut meta_node = OgonNode::new("Scene", "scene");
        meta_node.attributes.insert(
            "next_id".to_owned(),
            OgonValue::Int(i64::try_from(self.next_id).map_err(|_| {
                scene_invalid_data("scene next_id does not fit into signed OGON integer")
            })?),
        );
        meta_node.attributes.insert(
            "object_count".to_owned(),
            OgonValue::Int(i64::try_from(self.objects.len()).map_err(|_| {
                scene_limit("scene object count does not fit into signed OGON integer")
            })?),
        );
        document.graph.add_node(meta_node)?;

        for object in self.objects.values() {
            let node_id = format!("{OGON_NODE_OBJECT_PREFIX}{}", object.id.get());
            let mut node = OgonNode::new(OGON_NODE_OBJECT_TYPE, node_id);
            node.attributes.insert(
                "entity_id".to_owned(),
                OgonValue::Int(i64::try_from(object.id.get()).map_err(|_| {
                    scene_invalid_data("object id does not fit into signed OGON integer")
                })?),
            );
            node.attributes
                .insert("name".to_owned(), OgonValue::String(object.name.clone()));
            node.attributes
                .insert("active".to_owned(), OgonValue::Bool(object.active));
            node.attributes.insert(
                "position".to_owned(),
                ogon_vec2(object.transform.position, "position")?,
            );
            node.attributes.insert(
                "rotation".to_owned(),
                ogon_f32(object.transform.rotation_radians, "rotation")?,
            );
            node.attributes.insert(
                "scale".to_owned(),
                ogon_vec2(object.transform.scale, "scale")?,
            );
            node.attributes.insert(
                "velocity".to_owned(),
                ogon_vec2(object.velocity, "velocity")?,
            );
            document.graph.add_node(node)?;
        }
        validate_scene_ogon_metadata(&document.metadata)?;
        Ok(document)
    }

    /// Serialize the scene as canonical OGON text.
    pub fn to_ogon_string(&self) -> Result<String, SceneError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon_with_limits(&ogon_limits_for_game())?;
        if text.len() > MAX_OGON_BYTES {
            return Err(scene_limit(format!(
                "scene OGON output exceeds {MAX_OGON_BYTES} bytes"
            )));
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON scene document.
    ///
    /// The parse is transactional: invalid metadata, unknown/missing/duplicate
    /// fields, duplicate ids, non-finite values, or limit violations return an
    /// error without exposing a partial scene.
    pub fn from_ogon_string(text: &str) -> Result<Self, SceneError> {
        if text.len() > MAX_OGON_BYTES {
            return Err(scene_limit(format!(
                "scene OGON payload exceeds {MAX_OGON_BYTES} bytes"
            )));
        }
        let options = OgonParseOptions {
            limits: ogon_limits_for_game(),
            ..OgonParseOptions::default()
        };
        let document = OgonDocument::parse_with_options(text, &options)?;
        Self::from_ogon_document(&document)
    }

    /// Parse a strict schema-1 OGON scene document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, SceneError> {
        validate_scene_ogon_envelope(document)?;

        let mut scene = Scene::new();
        let mut next_id: Option<u64> = None;
        let mut declared_count: Option<usize> = None;
        let mut saw_meta = false;
        let mut maximum_id = 0_u64;

        for node in &document.graph.nodes {
            match node.type_name.as_str() {
                "Scene" => {
                    if saw_meta {
                        return Err(scene_invalid_ogon(
                            "scene OGON contains duplicate Scene meta node",
                        ));
                    }
                    if node.id != "scene" {
                        return Err(scene_invalid_ogon(
                            "scene OGON meta node id must be \"scene\"",
                        ));
                    }
                    if !node.tags.is_empty() {
                        return Err(scene_invalid_ogon("scene meta node must not have tags"));
                    }
                    check_ogon_keys(
                        &node.attributes,
                        &["next_id", "object_count"],
                        "scene meta node",
                    )?;
                    next_id = Some(parse_ogon_u64(
                        node.attributes.get("next_id"),
                        "scene next_id",
                    )?);
                    declared_count = Some(parse_ogon_usize(
                        node.attributes.get("object_count"),
                        "scene object_count",
                        MAX_SCENE_OBJECTS,
                    )?);
                    saw_meta = true;
                }
                OGON_NODE_OBJECT_TYPE => {
                    let object = parse_scene_object_ogon_node(node)?;
                    let id = object.id.get();
                    if scene.objects.insert(object.id, object).is_some() {
                        return Err(scene_invalid_ogon(format!(
                            "duplicate object id {id} in scene OGON"
                        )));
                    }
                    maximum_id = maximum_id.max(id);
                }
                other => {
                    return Err(scene_invalid_ogon(format!(
                        "unknown scene OGON node type {other:?}"
                    )));
                }
            }
        }

        if !saw_meta {
            return Err(scene_invalid_ogon("scene OGON is missing Scene meta node"));
        }
        let next_id = next_id.ok_or_else(|| scene_invalid_ogon("scene OGON is missing next_id"))?;
        let declared_count = declared_count
            .ok_or_else(|| scene_invalid_ogon("scene OGON is missing object_count"))?;
        if declared_count != scene.objects.len() {
            return Err(scene_invalid_ogon(format!(
                "scene OGON object_count {declared_count} does not match actual object count {}",
                scene.objects.len()
            )));
        }
        if next_id == 0 || next_id <= maximum_id {
            return Err(scene_invalid_ogon(
                "scene OGON next_id must be non-zero and exceed every object id",
            ));
        }
        scene.next_id = next_id;
        scene.validate_for_save()?;
        Ok(scene)
    }

    /// Save the scene as OGON text atomically (temp file + rename).
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), SceneError> {
        let text = self.to_ogon_string()?;
        atomic_write_text_file(path.as_ref(), &text)
    }

    /// Load a scene from an OGON file transactionally.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, SceneError> {
        let text = read_text_file_limited(path.as_ref(), MAX_OGON_BYTES)?;
        Self::from_ogon_string(&text)
    }
}

fn ogon_f32(value: f32, context: &str) -> Result<OgonValue, SceneError> {
    validate_finite_f32(value, context)?;
    Ok(OgonValue::Float(f64::from(value)))
}

fn ogon_vec2(value: Vec2, context: &str) -> Result<OgonValue, SceneError> {
    validate_vec2(value, context)?;
    Ok(OgonValue::Array(vec![
        OgonValue::Float(f64::from(value.x)),
        OgonValue::Float(f64::from(value.y)),
    ]))
}

fn validate_scene_ogon_metadata(metadata: &OgonMetadata) -> Result<(), SceneError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(scene_invalid_ogon(format!(
            "scene OGON metadata must declare version {OGON_VERSION:?}"
        )));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(scene_invalid_ogon(
            "scene OGON must not use author/description metadata",
        ));
    }
    let Some(format) = metadata.custom.get("format") else {
        return Err(scene_invalid_ogon(
            "scene OGON metadata is missing 'format'",
        ));
    };
    if format != GAME_SCENE_OGON_FORMAT {
        return Err(SceneError::UnsupportedOgonFormat(format.clone()));
    }
    let Some(schema) = metadata.custom.get("schema") else {
        return Err(scene_invalid_ogon(
            "scene OGON metadata is missing 'schema'",
        ));
    };
    if schema != GAME_SCENE_OGON_SCHEMA {
        return Err(SceneError::UnsupportedOgonSchema(schema.clone()));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(scene_invalid_ogon(format!(
                "unknown scene OGON metadata key '{key}'"
            )));
        }
    }
    Ok(())
}

fn validate_scene_ogon_envelope(document: &OgonDocument) -> Result<(), SceneError> {
    validate_scene_ogon_metadata(&document.metadata)?;
    if !document.schemas.is_empty() {
        return Err(scene_invalid_ogon(
            "scene OGON document must not contain schemas",
        ));
    }
    if !document.graph.edges.is_empty() {
        return Err(scene_invalid_ogon(
            "scene OGON document must not contain edges",
        ));
    }
    if !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
    {
        return Err(scene_invalid_ogon(
            "scene OGON document must not contain data/table/template blocks",
        ));
    }
    if document.graph.nodes.is_empty() {
        return Err(scene_invalid_ogon(
            "scene OGON document must contain a Scene meta node",
        ));
    }
    if document.graph.nodes.len() > MAX_SCENE_OBJECTS + 1 {
        return Err(scene_limit(format!(
            "scene OGON node count {} exceeds limit",
            document.graph.nodes.len()
        )));
    }
    Ok(())
}

fn check_ogon_keys(
    object: &BTreeMap<String, OgonValue>,
    allowed: &[&str],
    context: &str,
) -> Result<(), SceneError> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(scene_invalid_ogon(format!(
                "unknown field '{key}' in {context}"
            )));
        }
    }
    for key in allowed {
        if !object.contains_key(*key) {
            return Err(scene_invalid_ogon(format!(
                "missing field '{key}' in {context}"
            )));
        }
    }
    Ok(())
}

fn parse_ogon_u64(value: Option<&OgonValue>, context: &str) -> Result<u64, SceneError> {
    match value {
        Some(OgonValue::Int(number)) if *number >= 0 => Ok(*number as u64),
        Some(OgonValue::Int(_)) => Err(scene_invalid_ogon(format!(
            "{context} must be non-negative"
        ))),
        _ => Err(scene_invalid_ogon(format!("{context} must be an integer"))),
    }
}

fn parse_ogon_usize(
    value: Option<&OgonValue>,
    context: &str,
    max: usize,
) -> Result<usize, SceneError> {
    let number = parse_ogon_u64(value, context)?;
    let number = usize::try_from(number)
        .map_err(|_| scene_limit(format!("{context} does not fit into platform usize")))?;
    if number > max {
        return Err(scene_limit(format!(
            "{context} {number} exceeds limit {max}"
        )));
    }
    Ok(number)
}

fn parse_ogon_f32(value: Option<&OgonValue>, context: &str) -> Result<f32, SceneError> {
    match value {
        Some(OgonValue::Float(number))
            if number.is_finite() && number.abs() <= f64::from(f32::MAX) =>
        {
            Ok(*number as f32)
        }
        Some(OgonValue::Int(number))
            if (*number as f64).is_finite() && ((*number as f64).abs() <= f64::from(f32::MAX)) =>
        {
            Ok(*number as f32)
        }
        _ => Err(scene_invalid_ogon(format!(
            "{context} must be a finite number"
        ))),
    }
}

fn parse_ogon_vec2(value: Option<&OgonValue>, context: &str) -> Result<Vec2, SceneError> {
    let Some(OgonValue::Array(items)) = value else {
        return Err(scene_invalid_ogon(format!(
            "{context} must be an array [x, y]"
        )));
    };
    if items.len() != 2 {
        return Err(scene_invalid_ogon(format!(
            "{context} must contain exactly 2 elements"
        )));
    }
    let x = parse_ogon_f32(items.first(), &format!("{context}[0]"))?;
    let y = parse_ogon_f32(items.get(1), &format!("{context}[1]"))?;
    Ok(Vec2 { x, y })
}

fn parse_scene_object_ogon_node(node: &OgonNode) -> Result<GameObject, SceneError> {
    if node.type_name != OGON_NODE_OBJECT_TYPE {
        return Err(scene_invalid_ogon(format!(
            "expected node type {OGON_NODE_OBJECT_TYPE:?}, got {:?}",
            node.type_name
        )));
    }
    if !node.tags.is_empty() {
        return Err(scene_invalid_ogon("scene object node must not have tags"));
    }
    let expected_id_prefix = OGON_NODE_OBJECT_PREFIX;
    if !node.id.starts_with(expected_id_prefix) {
        return Err(scene_invalid_ogon(format!(
            "scene object node id must start with {expected_id_prefix:?}"
        )));
    }
    check_ogon_keys(
        &node.attributes,
        &[
            "entity_id",
            "name",
            "active",
            "position",
            "rotation",
            "scale",
            "velocity",
        ],
        "scene object node",
    )?;
    let entity_id = parse_ogon_u64(node.attributes.get("entity_id"), "entity_id")?;
    if entity_id == 0 {
        return Err(scene_invalid_ogon("entity_id must be non-zero"));
    }
    let expected_node_id = format!("{OGON_NODE_OBJECT_PREFIX}{entity_id}");
    if node.id != expected_node_id {
        return Err(scene_invalid_ogon(format!(
            "scene object node id {:?} does not match entity_id {entity_id}",
            node.id
        )));
    }
    let name = match node.attributes.get("name") {
        Some(OgonValue::String(name)) => name.clone(),
        _ => return Err(scene_invalid_ogon("object name must be a string")),
    };
    validate_object_name(&name)?;
    let active = match node.attributes.get("active") {
        Some(OgonValue::Bool(active)) => *active,
        _ => return Err(scene_invalid_ogon("object active must be a bool")),
    };
    let position = parse_ogon_vec2(node.attributes.get("position"), "position")?;
    let rotation_radians = parse_ogon_f32(node.attributes.get("rotation"), "rotation")?;
    let scale = parse_ogon_vec2(node.attributes.get("scale"), "scale")?;
    let velocity = parse_ogon_vec2(node.attributes.get("velocity"), "velocity")?;
    let object = GameObject {
        id: EntityId(entity_id),
        name,
        transform: Transform2D {
            position,
            rotation_radians,
            scale,
        },
        active,
        velocity,
    };
    validate_object(&object)?;
    Ok(object)
}

fn read_text_file_limited(path: &Path, max_bytes: usize) -> Result<String, SceneError> {
    let metadata = fs::metadata(path).map_err(|error| {
        SceneError::Io(format!(
            "failed to read metadata for {}: {error}",
            path.display()
        ))
    })?;
    if !metadata.is_file() {
        return Err(SceneError::Io(format!(
            "path is not a regular file: {}",
            path.display()
        )));
    }
    let len = usize::try_from(metadata.len())
        .map_err(|_| scene_limit(format!("file is too large: {}", path.display())))?;
    if len > max_bytes {
        return Err(scene_limit(format!(
            "file {} exceeds {max_bytes} bytes",
            path.display()
        )));
    }
    let bytes = fs::read(path)
        .map_err(|error| SceneError::Io(format!("failed to read {}: {error}", path.display())))?;
    if bytes.len() > max_bytes {
        return Err(scene_limit(format!(
            "file {} exceeds {max_bytes} bytes",
            path.display()
        )));
    }
    String::from_utf8(bytes).map_err(|error| {
        SceneError::Io(format!(
            "file {} is not UTF-8 text: {error}",
            path.display()
        ))
    })
}

fn atomic_write_text_file(path: &Path, text: &str) -> Result<(), SceneError> {
    if text.len() > MAX_OGON_BYTES {
        return Err(scene_limit(format!(
            "output exceeds {MAX_OGON_BYTES} bytes"
        )));
    }
    if path.exists() {
        let metadata = fs::metadata(path).map_err(|error| {
            SceneError::Io(format!(
                "failed to inspect target {}: {error}",
                path.display()
            ))
        })?;
        if !metadata.is_file() {
            return Err(SceneError::Io(format!(
                "target path is not a regular file: {}",
                path.display()
            )));
        }
    }
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent).map_err(|error| {
            SceneError::Io(format!(
                "failed to create parent directory {}: {error}",
                parent.display()
            ))
        })?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| SceneError::Io(format!("invalid target file name: {}", path.display())))?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let sequence = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_name = format!(".{file_name}.tmp-{}-{nonce}-{sequence}", std::process::id());
    let temp_path: PathBuf = parent.join(temp_name);

    let mut file = fs::File::create(&temp_path).map_err(|error| {
        SceneError::Io(format!(
            "failed to create temp file {}: {error}",
            temp_path.display()
        ))
    })?;
    file.write_all(text.as_bytes()).map_err(|error| {
        let _ = fs::remove_file(&temp_path);
        SceneError::Io(format!(
            "failed to write temp file {}: {error}",
            temp_path.display()
        ))
    })?;
    file.sync_all().map_err(|error| {
        let _ = fs::remove_file(&temp_path);
        SceneError::Io(format!(
            "failed to sync temp file {}: {error}",
            temp_path.display()
        ))
    })?;
    drop(file);

    // Prefer an atomic replace. On Windows `rename` fails when the destination
    // exists, so fall back to removing the old file and retrying the rename.
    if let Err(first_error) = fs::rename(&temp_path, path) {
        if !path.exists() {
            let _ = fs::remove_file(&temp_path);
            return Err(SceneError::Io(format!(
                "failed to rename temp file {} to {}: {first_error}",
                temp_path.display(),
                path.display()
            )));
        }
        fs::remove_file(path).map_err(|error| {
            let _ = fs::remove_file(&temp_path);
            SceneError::Io(format!(
                "failed to replace existing file {}: {error}",
                path.display()
            ))
        })?;
        fs::rename(&temp_path, path).map_err(|error| {
            let _ = fs::remove_file(&temp_path);
            SceneError::Io(format!(
                "failed to rename temp file {} to {}: {error}",
                temp_path.display(),
                path.display()
            ))
        })?;
    }
    Ok(())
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
    let entries = expect_object(value, &["id", "name", "transform", "active", "velocity"])?;
    let id = field(entries, "id")
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| serialization("invalid object id"))?;
    let name = field(entries, "name")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| serialization("invalid object name"))?;
    validate_object_name(name)?;
    let transform_entries = field(entries, "transform")
        .ok_or_else(|| serialization("missing object transform"))
        .and_then(|value| expect_object(value, &["x", "y", "rotation", "scale_x", "scale_y"]))?;
    let number = |key: &str| -> Result<f32, SceneError> {
        let value = field(transform_entries, key)
            .ok_or_else(|| serialization("missing transform component"))?;
        parse_f32_json_number(value, "transform component")
    };
    let active = match field(entries, "active") {
        Some(JsonValue::Bool(active)) => *active,
        _ => return Err(serialization("invalid object active flag")),
    };
    let velocity = match field(entries, "velocity") {
        Some(value) => parse_velocity_json(value)?,
        None => Vec2::default(),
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
        velocity,
    })
}

fn parse_f32_json_number(value: &JsonValue, context: &str) -> Result<f32, SceneError> {
    match value {
        JsonValue::Number(number) if number.is_finite() && number.abs() <= f64::from(f32::MAX) => {
            Ok(*number as f32)
        }
        _ => Err(serialization(&format!("invalid {context}"))),
    }
}

fn parse_velocity_json(value: &JsonValue) -> Result<Vec2, SceneError> {
    let entries = expect_object(value, &["x", "y"])?;
    let x = field(entries, "x")
        .ok_or_else(|| serialization("missing velocity.x"))
        .and_then(|value| parse_f32_json_number(value, "velocity component"))?;
    let y = field(entries, "y")
        .ok_or_else(|| serialization("missing velocity.y"))
        .and_then(|value| parse_f32_json_number(value, "velocity component"))?;
    Ok(Vec2 { x, y })
}

fn validate_object_name(name: &str) -> Result<(), SceneError> {
    if name.is_empty() {
        return Err(scene_invalid_data("object name must not be empty"));
    }
    if name.len() > MAX_SCENE_NAME_BYTES {
        return Err(scene_limit(format!(
            "object name exceeds {MAX_SCENE_NAME_BYTES} bytes"
        )));
    }
    if name.chars().any(char::is_control) {
        return Err(scene_invalid_data(
            "object name must not contain control characters",
        ));
    }
    Ok(())
}

fn validate_finite_f32(value: f32, context: &str) -> Result<(), SceneError> {
    if !value.is_finite() {
        return Err(scene_invalid_data(format!("{context} must be finite")));
    }
    Ok(())
}

fn validate_vec2(value: Vec2, context: &str) -> Result<(), SceneError> {
    validate_finite_f32(value.x, &format!("{context}.x"))?;
    validate_finite_f32(value.y, &format!("{context}.y"))
}

fn validate_transform(transform: Transform2D) -> Result<(), SceneError> {
    validate_vec2(transform.position, "position")?;
    validate_finite_f32(transform.rotation_radians, "rotation")?;
    validate_vec2(transform.scale, "scale")
}

fn validate_object(object: &GameObject) -> Result<(), SceneError> {
    if object.id.get() == 0 {
        return Err(scene_invalid_data("object id must be non-zero"));
    }
    validate_object_name(&object.name)?;
    validate_transform(object.transform)?;
    validate_vec2(object.velocity, "velocity")
}

#[derive(Clone, Debug, Eq, PartialEq)]
/// Errors produced by game save/playtest operations.
pub enum GameSaveError {
    /// Scene data is invalid.
    Scene(SceneError),
    /// OGON parsing/serialization failed.
    Ogon(String),
    /// OGON document structure/metadata is invalid.
    InvalidOgon(String),
    /// Unsupported OGON format identifier.
    UnsupportedOgonFormat(String),
    /// Unsupported OGON schema version.
    UnsupportedOgonSchema(String),
    /// Save exceeded a configured limit.
    LimitExceeded(String),
    /// Save field/value is invalid.
    InvalidData(String),
    /// File I/O failed.
    Io(String),
}

impl fmt::Display for GameSaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scene(error) => write!(f, "game save error: {error}"),
            Self::Ogon(message) => write!(f, "game save error: ogon: {message}"),
            Self::InvalidOgon(message) => write!(f, "game save error: invalid ogon: {message}"),
            Self::UnsupportedOgonFormat(format) => {
                write!(f, "game save error: unsupported ogon format '{format}'")
            }
            Self::UnsupportedOgonSchema(schema) => {
                write!(f, "game save error: unsupported ogon schema '{schema}'")
            }
            Self::LimitExceeded(message) => write!(f, "game save error: limit exceeded: {message}"),
            Self::InvalidData(message) => write!(f, "game save error: invalid data: {message}"),
            Self::Io(message) => write!(f, "game save error: io: {message}"),
        }
    }
}

impl std::error::Error for GameSaveError {}

impl From<SceneError> for GameSaveError {
    fn from(error: SceneError) -> Self {
        match error {
            SceneError::Ogon(message) => Self::Ogon(message),
            SceneError::InvalidOgon(message) => Self::InvalidOgon(message),
            SceneError::UnsupportedOgonFormat(format) => Self::UnsupportedOgonFormat(format),
            SceneError::UnsupportedOgonSchema(schema) => Self::UnsupportedOgonSchema(schema),
            SceneError::LimitExceeded(message) => Self::LimitExceeded(message),
            SceneError::Io(message) => Self::Io(message),
            other => Self::Scene(other),
        }
    }
}

impl From<OgonError> for GameSaveError {
    fn from(error: OgonError) -> Self {
        match &error {
            OgonError::Limit { .. } => Self::LimitExceeded(error.to_string()),
            _ => Self::Ogon(error.to_string()),
        }
    }
}

fn save_invalid_ogon(message: impl Into<String>) -> GameSaveError {
    GameSaveError::InvalidOgon(message.into())
}

fn save_invalid_data(message: impl Into<String>) -> GameSaveError {
    GameSaveError::InvalidData(message.into())
}

fn save_limit(message: impl Into<String>) -> GameSaveError {
    GameSaveError::LimitExceeded(message.into())
}

/// Deterministic playtest snapshot of a scene.
///
/// The snapshot stores scene data plus simulation counters. It is intended for
/// save/load and reproducible playtest continuation.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaytestState {
    scene: Scene,
    elapsed_seconds: f64,
    step_count: u64,
    seed: u64,
}

impl PlaytestState {
    /// Create a new playtest snapshot after validating invariants.
    pub fn new(
        scene: Scene,
        elapsed_seconds: f64,
        step_count: u64,
        seed: u64,
    ) -> Result<Self, GameSaveError> {
        let state = Self {
            scene,
            elapsed_seconds,
            step_count,
            seed,
        };
        state.validate()?;
        Ok(state)
    }

    #[must_use]
    /// Borrow the captured scene.
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    #[must_use]
    /// Elapsed simulated seconds.
    pub const fn elapsed_seconds(&self) -> f64 {
        self.elapsed_seconds
    }

    #[must_use]
    /// Number of fixed simulation steps applied.
    pub const fn step_count(&self) -> u64 {
        self.step_count
    }

    #[must_use]
    /// Deterministic playtest seed.
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    fn validate(&self) -> Result<(), GameSaveError> {
        self.scene.validate_for_save()?;
        if !self.elapsed_seconds.is_finite() || self.elapsed_seconds < 0.0 {
            return Err(save_invalid_data(
                "playtest elapsed_seconds must be finite and >= 0",
            ));
        }
        if self.elapsed_seconds > MAX_PLAYTEST_ELAPSED_SECONDS {
            return Err(save_limit(format!(
                "playtest elapsed_seconds {} exceeds {}",
                self.elapsed_seconds, MAX_PLAYTEST_ELAPSED_SECONDS
            )));
        }
        if self.step_count > MAX_PLAYTEST_STEPS {
            return Err(save_limit(format!(
                "playtest step_count {} exceeds {}",
                self.step_count, MAX_PLAYTEST_STEPS
            )));
        }
        if i64::try_from(self.seed).is_err() {
            return Err(save_invalid_data(
                "playtest seed exceeds supported signed 64-bit range",
            ));
        }
        Ok(())
    }

    /// Serialize the playtest snapshot to a strict canonical OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, GameSaveError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), GAME_SAVE_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), GAME_SAVE_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };

        let mut document = self.scene.to_ogon_document()?;
        // Rebuild as a save document: keep scene nodes but change metadata and add save node.
        document.metadata = metadata;

        let mut save_node = OgonNode::new(OGON_NODE_SAVE_TYPE, OGON_NODE_SAVE_ID);
        save_node.attributes.insert(
            "elapsed_seconds".to_owned(),
            OgonValue::Float(self.elapsed_seconds),
        );
        save_node.attributes.insert(
            "step_count".to_owned(),
            OgonValue::Int(i64::try_from(self.step_count).map_err(|_| {
                save_invalid_data("step_count does not fit into signed OGON integer")
            })?),
        );
        save_node.attributes.insert(
            "seed".to_owned(),
            OgonValue::Int(
                i64::try_from(self.seed)
                    .map_err(|_| save_invalid_data("seed does not fit into signed OGON integer"))?,
            ),
        );
        // Insert save node at the beginning for stable/canonical layout.
        document.graph.nodes.insert(0, save_node);
        validate_save_ogon_metadata(&document.metadata)?;
        Ok(document)
    }

    /// Serialize the playtest snapshot as canonical OGON text.
    pub fn to_ogon_string(&self) -> Result<String, GameSaveError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon_with_limits(&ogon_limits_for_game())?;
        if text.len() > MAX_OGON_BYTES {
            return Err(save_limit(format!(
                "game save OGON output exceeds {MAX_OGON_BYTES} bytes"
            )));
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON playtest snapshot.
    pub fn from_ogon_string(text: &str) -> Result<Self, GameSaveError> {
        if text.len() > MAX_OGON_BYTES {
            return Err(save_limit(format!(
                "game save OGON payload exceeds {MAX_OGON_BYTES} bytes"
            )));
        }
        let options = OgonParseOptions {
            limits: ogon_limits_for_game(),
            ..OgonParseOptions::default()
        };
        let document = OgonDocument::parse_with_options(text, &options)?;
        Self::from_ogon_document(&document)
    }

    /// Parse a strict schema-1 OGON playtest snapshot.
    #[allow(clippy::too_many_lines)] // Exhaustive schema/GL command dispatch kept linear with strict validation order.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, GameSaveError> {
        validate_save_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(save_invalid_ogon("game save OGON must not contain schemas"));
        }
        if !document.graph.edges.is_empty() {
            return Err(save_invalid_ogon("game save OGON must not contain edges"));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(save_invalid_ogon(
                "game save OGON must not contain data/table/template blocks",
            ));
        }
        if document.graph.nodes.len() > MAX_SCENE_OBJECTS.saturating_add(2) {
            return Err(save_limit(format!(
                "game save OGON node count {} exceeds limit",
                document.graph.nodes.len()
            )));
        }

        let mut elapsed_seconds: Option<f64> = None;
        let mut step_count: Option<u64> = None;
        let mut seed: Option<u64> = None;
        let mut save_nodes = 0_usize;
        let mut scene_nodes: Vec<OgonNode> = Vec::new();

        for node in &document.graph.nodes {
            match node.type_name.as_str() {
                OGON_NODE_SAVE_TYPE => {
                    save_nodes += 1;
                    if save_nodes > 1 {
                        return Err(save_invalid_ogon(
                            "game save OGON contains duplicate save node",
                        ));
                    }
                    if node.id != OGON_NODE_SAVE_ID {
                        return Err(save_invalid_ogon("game save node id must be \"save\""));
                    }
                    if !node.tags.is_empty() {
                        return Err(save_invalid_ogon("game save node must not have tags"));
                    }
                    check_ogon_keys_save(
                        &node.attributes,
                        &["elapsed_seconds", "step_count", "seed"],
                        "game save node",
                    )?;
                    elapsed_seconds = Some(parse_ogon_f64_save(
                        node.attributes.get("elapsed_seconds"),
                        "elapsed_seconds",
                    )?);
                    step_count = Some(parse_ogon_u64_save(
                        node.attributes.get("step_count"),
                        "step_count",
                    )?);
                    seed = Some(parse_ogon_u64_save(node.attributes.get("seed"), "seed")?);
                }
                "Scene" | OGON_NODE_OBJECT_TYPE => {
                    scene_nodes.push(node.clone());
                }
                other => {
                    return Err(save_invalid_ogon(format!(
                        "unknown game save OGON node type {other:?}"
                    )));
                }
            }
        }

        if save_nodes == 0 {
            return Err(save_invalid_ogon(
                "game save OGON is missing PlaytestState node",
            ));
        }
        let elapsed_seconds = elapsed_seconds
            .ok_or_else(|| save_invalid_ogon("game save is missing elapsed_seconds"))?;
        let step_count =
            step_count.ok_or_else(|| save_invalid_ogon("game save is missing step_count"))?;
        let seed = seed.ok_or_else(|| save_invalid_ogon("game save is missing seed"))?;

        // Reconstruct scene document metadata for strict scene parsing.
        let mut scene_custom = BTreeMap::new();
        scene_custom.insert("format".to_owned(), GAME_SCENE_OGON_FORMAT.to_owned());
        scene_custom.insert("schema".to_owned(), GAME_SCENE_OGON_SCHEMA.to_owned());
        let scene_doc = OgonDocument {
            metadata: OgonMetadata {
                version: Some(OGON_VERSION.to_owned()),
                author: None,
                description: None,
                custom: scene_custom,
            },
            graph: crate::ogon::OgonGraph {
                nodes: scene_nodes,
                edges: Vec::new(),
                data_blocks: BTreeMap::new(),
                tables: BTreeMap::new(),
                templates: BTreeMap::new(),
            },
            schemas: crate::ogon::OgonSchemaRegistry::default(),
        };
        let scene = Scene::from_ogon_document(&scene_doc)?;

        let state = Self {
            scene,
            elapsed_seconds,
            step_count,
            seed,
        };
        state.validate()?;
        Ok(state)
    }

    /// Save the playtest snapshot as OGON text atomically.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> Result<(), GameSaveError> {
        let text = self.to_ogon_string()?;
        atomic_write_text_file(path.as_ref(), &text).map_err(GameSaveError::from)
    }

    /// Load a playtest snapshot from an OGON file transactionally.
    pub fn load_from_file(path: impl AsRef<Path>) -> Result<Self, GameSaveError> {
        let text =
            read_text_file_limited(path.as_ref(), MAX_OGON_BYTES).map_err(GameSaveError::from)?;
        Self::from_ogon_string(&text)
    }
}

fn validate_save_ogon_metadata(metadata: &OgonMetadata) -> Result<(), GameSaveError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(save_invalid_ogon(format!(
            "game save OGON metadata must declare version {OGON_VERSION:?}"
        )));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(save_invalid_ogon(
            "game save OGON must not use author/description metadata",
        ));
    }
    let Some(format) = metadata.custom.get("format") else {
        return Err(save_invalid_ogon(
            "game save OGON metadata is missing 'format'",
        ));
    };
    if format != GAME_SAVE_OGON_FORMAT {
        return Err(GameSaveError::UnsupportedOgonFormat(format.clone()));
    }
    let Some(schema) = metadata.custom.get("schema") else {
        return Err(save_invalid_ogon(
            "game save OGON metadata is missing 'schema'",
        ));
    };
    if schema != GAME_SAVE_OGON_SCHEMA {
        return Err(GameSaveError::UnsupportedOgonSchema(schema.clone()));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(save_invalid_ogon(format!(
                "unknown game save OGON metadata key '{key}'"
            )));
        }
    }
    Ok(())
}

fn check_ogon_keys_save(
    object: &BTreeMap<String, OgonValue>,
    allowed: &[&str],
    context: &str,
) -> Result<(), GameSaveError> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(save_invalid_ogon(format!(
                "unknown field '{key}' in {context}"
            )));
        }
    }
    for key in allowed {
        if !object.contains_key(*key) {
            return Err(save_invalid_ogon(format!(
                "missing field '{key}' in {context}"
            )));
        }
    }
    Ok(())
}

fn parse_ogon_u64_save(value: Option<&OgonValue>, context: &str) -> Result<u64, GameSaveError> {
    match value {
        Some(OgonValue::Int(number)) if *number >= 0 => Ok(*number as u64),
        Some(OgonValue::Int(_)) => {
            Err(save_invalid_ogon(format!("{context} must be non-negative")))
        }
        _ => Err(save_invalid_ogon(format!("{context} must be an integer"))),
    }
}

fn parse_ogon_f64_save(value: Option<&OgonValue>, context: &str) -> Result<f64, GameSaveError> {
    match value {
        Some(OgonValue::Float(number)) if number.is_finite() => Ok(*number),
        Some(OgonValue::Int(number)) => Ok(*number as f64),
        _ => Err(save_invalid_ogon(format!(
            "{context} must be a finite number"
        ))),
    }
}

impl Scene {
    /// Capture a deterministic playtest snapshot.
    pub fn snapshot_playtest(
        &self,
        elapsed_seconds: f64,
        step_count: u64,
        seed: u64,
    ) -> Result<PlaytestState, GameSaveError> {
        PlaytestState::new(self.clone(), elapsed_seconds, step_count, seed)
    }

    /// Restore a scene from a playtest snapshot transactionally.
    pub fn restore_playtest(state: &PlaytestState) -> Result<Self, GameSaveError> {
        state.validate()?;
        let restored = state.scene.clone();
        restored.validate_for_save()?;
        Ok(restored)
    }
}

/// Deterministic fixed-step playtest runner.
///
/// Contract: each `step_fixed(dt_seconds)` integrates active object positions by
/// their own stored `velocity` (`position += velocity * dt`), then increases
/// `elapsed_seconds` and `step_count`. No randomness is used; the `seed` is
/// stored for deterministic scenario/playtest identity and save/load round-trips.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaytestRunner {
    scene: Scene,
    elapsed_seconds: f64,
    step_count: u64,
    seed: u64,
}

impl PlaytestRunner {
    /// Create a new deterministic playtest session.
    pub fn new(scene: Scene, seed: u64) -> Result<Self, GameSaveError> {
        let runner = Self {
            scene,
            elapsed_seconds: 0.0,
            step_count: 0,
            seed,
        };
        runner.scene.validate_for_save()?;
        Ok(runner)
    }

    #[must_use]
    /// Borrow the current scene.
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// Borrow the current scene mutably.
    pub fn scene_mut(&mut self) -> &mut Scene {
        &mut self.scene
    }

    #[must_use]
    /// Elapsed simulated seconds.
    pub const fn elapsed_seconds(&self) -> f64 {
        self.elapsed_seconds
    }

    #[must_use]
    /// Number of fixed steps applied.
    pub const fn step_count(&self) -> u64 {
        self.step_count
    }

    #[must_use]
    /// Deterministic playtest seed.
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Advance simulation by one fixed step.
    ///
    /// This method is transactional with respect to invalid input: NaN/Inf,
    /// negative, or over-limit `dt_seconds` is rejected before mutation.
    pub fn step_fixed(&mut self, dt_seconds: f32) -> Result<(), GameSaveError> {
        if !dt_seconds.is_finite() || dt_seconds < 0.0 {
            return Err(save_invalid_data("fixed step dt must be finite and >= 0"));
        }
        if dt_seconds > MAX_FIXED_DT_SECONDS {
            return Err(save_limit(format!(
                "fixed step dt {dt_seconds} exceeds {MAX_FIXED_DT_SECONDS}"
            )));
        }
        let next_step = self
            .step_count
            .checked_add(1)
            .ok_or_else(|| save_limit("playtest step_count overflow"))?;
        if next_step > MAX_PLAYTEST_STEPS {
            return Err(save_limit(format!(
                "playtest step_count {next_step} exceeds {MAX_PLAYTEST_STEPS}"
            )));
        }
        let next_elapsed = self.elapsed_seconds + f64::from(dt_seconds);
        if !next_elapsed.is_finite() || next_elapsed < 0.0 {
            return Err(save_invalid_data("playtest elapsed_seconds became invalid"));
        }
        if next_elapsed > MAX_PLAYTEST_ELAPSED_SECONDS {
            return Err(save_limit(format!(
                "playtest elapsed_seconds {next_elapsed} exceeds {MAX_PLAYTEST_ELAPSED_SECONDS}"
            )));
        }

        // Validate the whole scene and integration result before mutating anything,
        // so a failure in a later object never leaves earlier objects half-stepped.
        self.scene.validate_for_save()?;
        let dt = dt_seconds;
        for object in self.scene.active_objects() {
            validate_vec2(object.velocity, "velocity")?;
            let next_x = object.transform.position.x + object.velocity.x * dt;
            let next_y = object.transform.position.y + object.velocity.y * dt;
            if !next_x.is_finite() || !next_y.is_finite() {
                return Err(save_invalid_data(
                    "playtest integration produced non-finite position",
                ));
            }
        }

        // Deterministic integration over stable BTreeMap order.
        for object in self.scene.objects.values_mut() {
            if !object.active {
                continue;
            }
            object.transform.position.x += object.velocity.x * dt;
            object.transform.position.y += object.velocity.y * dt;
        }

        self.step_count = next_step;
        self.elapsed_seconds = next_elapsed;
        Ok(())
    }

    /// Capture the current deterministic playtest snapshot.
    pub fn snapshot(&self) -> Result<PlaytestState, GameSaveError> {
        PlaytestState::new(
            self.scene.clone(),
            self.elapsed_seconds,
            self.step_count,
            self.seed,
        )
    }

    /// Restore state transactionally. Current state is unchanged on error.
    pub fn restore(&mut self, state: &PlaytestState) -> Result<(), GameSaveError> {
        let restored_scene = Scene::restore_playtest(state)?;
        let next = PlaytestState::new(
            restored_scene,
            state.elapsed_seconds(),
            state.step_count(),
            state.seed(),
        )?;
        self.scene = next.scene;
        self.elapsed_seconds = next.elapsed_seconds;
        self.step_count = next.step_count;
        self.seed = next.seed;
        Ok(())
    }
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

    static TEST_TEMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos());
            let sequence = TEST_TEMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "threetone-game-{label}-{}-{nanos}-{sequence}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn assert_no_temp_files(directory: &Path) {
        for entry in fs::read_dir(directory).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".tmp-"), "leftover temp file: {name}");
        }
    }

    fn populated_scene() -> (Scene, EntityId, EntityId) {
        let mut scene = Scene::new();
        let player = scene.spawn("Игрок").unwrap();
        let platform = scene.spawn("platform").unwrap();
        let removed = scene.spawn("temporary").unwrap();
        scene.despawn(removed);
        let player_object = scene.get_mut(player).unwrap();
        player_object.set_transform(Transform2D {
            position: Vec2 { x: 1.5, y: -2.25 },
            rotation_radians: 0.5,
            scale: Vec2 { x: 2.0, y: 0.5 },
        });
        player_object.set_velocity(Vec2 { x: 3.0, y: -1.25 });
        let platform_object = scene.get_mut(platform).unwrap();
        platform_object.set_transform(Transform2D {
            position: Vec2 { x: -4.0, y: 8.0 },
            rotation_radians: -1.5,
            scale: Vec2 { x: 0.25, y: 3.0 },
        });
        platform_object.set_active(false);
        platform_object.set_velocity(Vec2 { x: -0.5, y: 0.0 });
        (scene, player, platform)
    }

    fn meta_node_mut(document: &mut OgonDocument) -> &mut OgonNode {
        document
            .graph
            .nodes
            .iter_mut()
            .find(|node| node.type_name == "Scene")
            .unwrap()
    }

    fn object_node_mut<'a>(document: &'a mut OgonDocument, id: &str) -> &'a mut OgonNode {
        document
            .graph
            .nodes
            .iter_mut()
            .find(|node| node.id == id)
            .unwrap()
    }

    fn save_node_mut(document: &mut OgonDocument) -> &mut OgonNode {
        document
            .graph
            .nodes
            .iter_mut()
            .find(|node| node.type_name == OGON_NODE_SAVE_TYPE)
            .unwrap()
    }

    #[test]
    fn scene_ogon_round_trip_preserves_objects_metadata_and_next_id() {
        let (scene, player, platform) = populated_scene();
        let text = scene.to_ogon_string().unwrap();
        assert!(text.starts_with("#!ogon version 1.0\n"));
        assert!(text.contains("#!format \"3tone.game.scene\""));
        assert!(text.contains("#!schema \"1\""));
        let restored = Scene::from_ogon_string(&text).unwrap();
        assert_eq!(restored, scene);
        assert_eq!(restored.len(), 2);
        let restored_player = restored.get(player).unwrap();
        assert_eq!(restored_player.name(), "Игрок");
        assert_eq!(
            restored_player.transform(),
            Transform2D {
                position: Vec2 { x: 1.5, y: -2.25 },
                rotation_radians: 0.5,
                scale: Vec2 { x: 2.0, y: 0.5 },
            }
        );
        assert_eq!(restored_player.velocity(), Vec2 { x: 3.0, y: -1.25 });
        assert!(restored_player.is_active());
        let restored_platform = restored.get(platform).unwrap();
        assert_eq!(restored_platform.name(), "platform");
        assert!(!restored_platform.is_active());
        assert_eq!(restored_platform.velocity(), Vec2 { x: -0.5, y: 0.0 });
        assert!(restored.get(EntityId(3)).is_none());
        let mut restored = restored;
        assert_eq!(restored.spawn("next").unwrap().get(), 4);
    }

    #[test]
    fn scene_ogon_is_canonical_and_stable() {
        let (scene, ..) = populated_scene();
        let first = scene.to_ogon_string().unwrap();
        let second = scene.to_ogon_string().unwrap();
        assert_eq!(first, second);
        let o1 = first.find("@GameObject o1").unwrap();
        let o2 = first.find("@GameObject o2").unwrap();
        assert!(o1 < o2);
        let restored = Scene::from_ogon_string(&first).unwrap();
        assert_eq!(restored.to_ogon_string().unwrap(), first);
        let lines: Vec<&str> = first.lines().collect();
        assert_eq!(lines.len(), 6);
        let reordered = format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n",
            lines[0], lines[1], lines[2], lines[5], lines[4], lines[3]
        );
        let from_reordered = Scene::from_ogon_string(&reordered).unwrap();
        assert_eq!(from_reordered, scene);
        assert_eq!(from_reordered.to_ogon_string().unwrap(), first);
    }

    #[test]
    fn scene_spawn_validates_names_without_consuming_ids() {
        let mut scene = Scene::new();
        assert!(matches!(scene.spawn(""), Err(SceneError::InvalidData(_))));
        assert!(matches!(
            scene.spawn("bad\nname"),
            Err(SceneError::InvalidData(_))
        ));
        assert!(matches!(
            scene.spawn("bad\u{0}name"),
            Err(SceneError::InvalidData(_))
        ));
        assert!(matches!(
            scene.spawn("x".repeat(MAX_SCENE_NAME_BYTES + 1)),
            Err(SceneError::LimitExceeded(_))
        ));
        assert!(scene.is_empty());
        let cyrillic_max = "ё".repeat(MAX_SCENE_NAME_BYTES / 2);
        assert_eq!(cyrillic_max.len(), MAX_SCENE_NAME_BYTES);
        let first = scene.spawn(cyrillic_max).unwrap();
        assert_eq!(first.get(), 1);
        let second = scene.spawn("x".repeat(MAX_SCENE_NAME_BYTES)).unwrap();
        assert_eq!(second.get(), 2);
        assert_eq!(scene.len(), 2);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn scene_ogon_rejects_json_and_malformed_documents() {
        let (scene, ..) = populated_scene();
        let json = scene.to_json().unwrap();
        assert!(matches!(
            Scene::from_ogon_string(&json),
            Err(SceneError::Ogon(_))
        ));
        assert!(matches!(
            Scene::from_ogon_string("not an ogon document {"),
            Err(SceneError::Ogon(_))
        ));

        let document = scene.to_ogon_document().unwrap();
        let mut bad = document.clone();
        bad.metadata
            .custom
            .insert("format".to_owned(), "other.scene".to_owned());
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::UnsupportedOgonFormat(ref format)) if format == "other.scene"
        ));

        let mut bad = document.clone();
        bad.metadata
            .custom
            .insert("schema".to_owned(), "2".to_owned());
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::UnsupportedOgonSchema(ref schema)) if schema == "2"
        ));

        let mut bad = document.clone();
        bad.metadata.custom.remove("format");
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata.custom.remove("schema");
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata
            .custom
            .insert("extra".to_owned(), "value".to_owned());
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata.version = Some("2.0".to_owned());
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata.author = Some("author".to_owned());
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata.description = Some("description".to_owned());
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.graph.nodes.push(OgonNode::new("Alien", "x"));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        let duplicate_meta = bad.graph.nodes[0].clone();
        bad.graph.nodes.push(duplicate_meta);
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.graph.edges.push(crate::ogon::OgonEdge::directed(
            "link",
            vec![crate::ogon::OgonEndpoint::new(
                "o1",
                0,
                crate::ogon::OgonRole::Out,
            )],
            vec![crate::ogon::OgonEndpoint::new(
                "o2",
                0,
                crate::ogon::OgonRole::In,
            )],
        ));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.graph
            .insert_data_block("data", OgonValue::Object(BTreeMap::new()))
            .unwrap();
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        meta_node_mut(&mut bad).attributes.remove("next_id");
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        meta_node_mut(&mut bad)
            .attributes
            .insert("object_count".to_owned(), OgonValue::Int(5));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        meta_node_mut(&mut bad).attributes.insert(
            "object_count".to_owned(),
            OgonValue::Int(
                i64::try_from(MAX_SCENE_OBJECTS)
                    .ok()
                    .and_then(|count| count.checked_add(1))
                    .unwrap(),
            ),
        );
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::LimitExceeded(_))
        ));

        let mut bad = document.clone();
        meta_node_mut(&mut bad)
            .attributes
            .insert("next_id".to_owned(), OgonValue::Int(0));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        meta_node_mut(&mut bad)
            .attributes
            .insert("next_id".to_owned(), OgonValue::Int(2));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .remove("velocity");
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .insert("extra".to_owned(), OgonValue::Int(1));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .insert("name".to_owned(), OgonValue::String(String::new()));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidData(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .insert("name".to_owned(), OgonValue::String("bad\nname".to_owned()));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidData(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1").attributes.insert(
            "name".to_owned(),
            OgonValue::String("x".repeat(MAX_SCENE_NAME_BYTES + 1)),
        );
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::LimitExceeded(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .insert("name".to_owned(), OgonValue::Int(1));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .insert("active".to_owned(), OgonValue::String("true".to_owned()));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1").attributes.insert(
            "position".to_owned(),
            OgonValue::Array(vec![OgonValue::Int(1)]),
        );
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1").attributes.insert(
            "position".to_owned(),
            OgonValue::Array(vec![OgonValue::Float(f64::NAN), OgonValue::Int(0)]),
        );
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .insert("rotation".to_owned(), OgonValue::Float(f64::INFINITY));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1").attributes.insert(
            "scale".to_owned(),
            OgonValue::Array(vec![OgonValue::Int(1), OgonValue::String("2".to_owned())]),
        );
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .insert("entity_id".to_owned(), OgonValue::Int(0));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1")
            .attributes
            .insert("entity_id".to_owned(), OgonValue::Int(2));
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1").tags.push("tag".to_owned());
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        let duplicate_object = object_node_mut(&mut bad, "o1").clone();
        bad.graph.nodes.push(duplicate_object);
        assert!(matches!(
            Scene::from_ogon_document(&bad),
            Err(SceneError::InvalidOgon(_))
        ));
    }

    #[test]
    fn scene_json_legacy_scene_without_velocity_defaults_to_zero() {
        let legacy = r#"{"schema_version":1,"next_id":2,"objects":[{"id":1,"name":"legacy","transform":{"x":1.0,"y":2.0,"rotation":0.25,"scale_x":2.0,"scale_y":3.0},"active":false}]}"#;
        let mut scene = Scene::from_json(legacy).unwrap();
        let object = scene.objects().next().unwrap();
        let id = object.id();
        assert_eq!(id.get(), 1);
        assert_eq!(object.velocity(), Vec2::default());
        assert_eq!(object.name(), "legacy");
        assert!(!object.is_active());
        assert_eq!(object.transform().position, Vec2 { x: 1.0, y: 2.0 });
        scene
            .get_mut(id)
            .unwrap()
            .set_velocity(Vec2 { x: 4.0, y: -5.0 });
        let json = scene.to_json().unwrap();
        assert!(json.contains("\"velocity\""));
        let round_trip = Scene::from_json(&json).unwrap();
        assert_eq!(round_trip, scene);
    }

    #[test]
    fn scene_file_save_load_is_atomic_and_cleans_temp_files() {
        let directory = TempDir::new("scene-file");
        let path = directory.path().join("scene.ogon");
        let (scene, ..) = populated_scene();
        scene.save_to_file(&path).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            scene.to_ogon_string().unwrap()
        );
        assert_eq!(Scene::load_from_file(&path).unwrap(), scene);
        assert_no_temp_files(directory.path());

        let mut replacement = Scene::new();
        replacement.spawn("replacement").unwrap();
        replacement.save_to_file(&path).unwrap();
        assert_eq!(Scene::load_from_file(&path).unwrap(), replacement);
        assert_no_temp_files(directory.path());

        let directory_target = directory.path().join("directory-target");
        fs::create_dir(&directory_target).unwrap();
        assert!(matches!(
            scene.save_to_file(&directory_target),
            Err(SceneError::Io(_))
        ));
        assert!(directory_target.is_dir());
        assert_no_temp_files(directory.path());

        let missing = directory.path().join("missing.ogon");
        assert!(matches!(
            Scene::load_from_file(&missing),
            Err(SceneError::Io(_))
        ));
        assert!(matches!(
            read_text_file_limited(&path, 4),
            Err(SceneError::LimitExceeded(_))
        ));
        assert!(matches!(
            read_text_file_limited(&directory_target, MAX_OGON_BYTES),
            Err(SceneError::Io(_))
        ));
        let invalid_utf8 = directory.path().join("invalid-utf8.ogon");
        fs::write(&invalid_utf8, [0xff_u8, 0xfe]).unwrap();
        assert!(matches!(
            Scene::load_from_file(&invalid_utf8),
            Err(SceneError::Io(_))
        ));
        let invalid_text = directory.path().join("invalid-text.ogon");
        fs::write(&invalid_text, "not ogon {").unwrap();
        assert!(matches!(
            Scene::load_from_file(&invalid_text),
            Err(SceneError::Ogon(_))
        ));
        assert_no_temp_files(directory.path());
    }

    #[test]
    fn playtest_state_ogon_round_trip_is_canonical_and_deterministic() {
        let (scene, ..) = populated_scene();
        let state = scene.snapshot_playtest(1.25, 7, 42).unwrap();
        assert_eq!(state.scene(), &scene);
        assert_eq!(state.elapsed_seconds(), 1.25);
        assert_eq!(state.step_count(), 7);
        assert_eq!(state.seed(), 42);
        let text = state.to_ogon_string().unwrap();
        assert!(text.starts_with("#!ogon version 1.0\n"));
        assert!(text.contains("#!format \"3tone.game.save\""));
        assert!(text.contains("#!schema \"1\""));
        assert!(text.contains("@PlaytestState save"));
        assert_eq!(state.to_ogon_string().unwrap(), text);
        let restored = PlaytestState::from_ogon_string(&text).unwrap();
        assert_eq!(restored, state);
        assert_eq!(restored.scene(), &scene);
        assert_eq!(restored.to_ogon_string().unwrap(), text);
        let max_seed = PlaytestState::new(
            scene.clone(),
            0.0,
            MAX_PLAYTEST_STEPS,
            u64::try_from(i64::MAX).unwrap(),
        )
        .unwrap();
        let max_seed_text = max_seed.to_ogon_string().unwrap();
        let max_seed_restored = PlaytestState::from_ogon_string(&max_seed_text).unwrap();
        assert_eq!(max_seed_restored, max_seed);
        assert_eq!(Scene::restore_playtest(&restored).unwrap(), scene);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn playtest_state_validation_and_ogon_rejections() {
        let (scene, ..) = populated_scene();
        assert!(matches!(
            PlaytestState::new(scene.clone(), f64::NAN, 0, 0),
            Err(GameSaveError::InvalidData(_))
        ));
        assert!(matches!(
            PlaytestState::new(scene.clone(), -0.5, 0, 0),
            Err(GameSaveError::InvalidData(_))
        ));
        assert!(matches!(
            PlaytestState::new(scene.clone(), f64::INFINITY, 0, 0),
            Err(GameSaveError::InvalidData(_))
        ));
        assert!(matches!(
            PlaytestState::new(scene.clone(), MAX_PLAYTEST_ELAPSED_SECONDS + 1.0, 0, 0),
            Err(GameSaveError::LimitExceeded(_))
        ));
        assert!(matches!(
            PlaytestState::new(scene.clone(), 0.0, MAX_PLAYTEST_STEPS + 1, 0),
            Err(GameSaveError::LimitExceeded(_))
        ));
        assert!(matches!(
            PlaytestState::new(scene.clone(), 0.0, 0, u64::MAX),
            Err(GameSaveError::InvalidData(_))
        ));
        assert!(PlaytestState::new(scene.clone(), 0.0, 0, 0).is_ok());
        assert!(PlaytestState::new(
            scene.clone(),
            MAX_PLAYTEST_ELAPSED_SECONDS,
            MAX_PLAYTEST_STEPS,
            u64::try_from(i64::MAX).unwrap(),
        )
        .is_ok());
        assert!(matches!(
            scene.snapshot_playtest(f64::NAN, 0, 0),
            Err(GameSaveError::InvalidData(_))
        ));

        let state = scene.snapshot_playtest(2.5, 3, 9).unwrap();
        let json = scene.to_json().unwrap();
        assert!(matches!(
            PlaytestState::from_ogon_string(&json),
            Err(GameSaveError::Ogon(_))
        ));
        assert!(matches!(
            PlaytestState::from_ogon_string("not a save {"),
            Err(GameSaveError::Ogon(_))
        ));
        let document = state.to_ogon_document().unwrap();

        let mut bad = document.clone();
        bad.metadata
            .custom
            .insert("format".to_owned(), "other.save".to_owned());
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::UnsupportedOgonFormat(ref format)) if format == "other.save"
        ));

        let mut bad = document.clone();
        bad.metadata
            .custom
            .insert("schema".to_owned(), "9".to_owned());
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::UnsupportedOgonSchema(ref schema)) if schema == "9"
        ));

        let mut bad = document.clone();
        bad.metadata.custom.remove("format");
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata.custom.remove("schema");
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata
            .custom
            .insert("extra".to_owned(), "value".to_owned());
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata.version = Some("2.0".to_owned());
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.metadata.author = Some("author".to_owned());
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.graph.nodes.push(OgonNode::new("Alien", "x"));
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        let duplicate_save = save_node_mut(&mut bad).clone();
        bad.graph.nodes.push(duplicate_save);
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad).id = "other".to_owned();
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad).tags.push("tag".to_owned());
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        for field in ["elapsed_seconds", "step_count", "seed"] {
            let mut bad = document.clone();
            save_node_mut(&mut bad).attributes.remove(field);
            assert!(matches!(
                PlaytestState::from_ogon_document(&bad),
                Err(GameSaveError::InvalidOgon(_))
            ));
        }

        let mut bad = document.clone();
        save_node_mut(&mut bad)
            .attributes
            .insert("extra".to_owned(), OgonValue::Int(1));
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad).attributes.insert(
            "elapsed_seconds".to_owned(),
            OgonValue::String("1.0".to_owned()),
        );
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad)
            .attributes
            .insert("elapsed_seconds".to_owned(), OgonValue::Float(f64::NAN));
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad).attributes.insert(
            "elapsed_seconds".to_owned(),
            OgonValue::Float(f64::INFINITY),
        );
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad)
            .attributes
            .insert("elapsed_seconds".to_owned(), OgonValue::Float(-1.0));
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidData(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad).attributes.insert(
            "elapsed_seconds".to_owned(),
            OgonValue::Float(MAX_PLAYTEST_ELAPSED_SECONDS + 1.0),
        );
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::LimitExceeded(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad)
            .attributes
            .insert("step_count".to_owned(), OgonValue::Int(-1));
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad).attributes.insert(
            "step_count".to_owned(),
            OgonValue::Int(
                i64::try_from(MAX_PLAYTEST_STEPS)
                    .ok()
                    .and_then(|steps| steps.checked_add(1))
                    .unwrap(),
            ),
        );
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::LimitExceeded(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad)
            .attributes
            .insert("step_count".to_owned(), OgonValue::Float(1.0));
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad)
            .attributes
            .insert("seed".to_owned(), OgonValue::Int(-1));
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        save_node_mut(&mut bad)
            .attributes
            .insert("seed".to_owned(), OgonValue::String("7".to_owned()));
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        bad.graph.nodes.retain(|node| node.type_name != "Scene");
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut bad = document.clone();
        object_node_mut(&mut bad, "o1").attributes.remove("name");
        assert!(matches!(
            PlaytestState::from_ogon_document(&bad),
            Err(GameSaveError::InvalidOgon(_))
        ));

        let mut corrupt_scene = Scene::new();
        let corrupt_id = corrupt_scene.spawn("corrupt").unwrap();
        corrupt_scene
            .get_mut(corrupt_id)
            .unwrap()
            .set_transform(Transform2D {
                position: Vec2 {
                    x: f32::NAN,
                    y: 0.0,
                },
                rotation_radians: 0.0,
                scale: Vec2 { x: 1.0, y: 1.0 },
            });
        let corrupt_state = PlaytestState {
            scene: corrupt_scene,
            elapsed_seconds: 0.0,
            step_count: 0,
            seed: 1,
        };
        assert!(matches!(
            Scene::restore_playtest(&corrupt_state),
            Err(GameSaveError::Scene(SceneError::InvalidData(_)))
        ));
    }

    #[test]
    fn playtest_state_file_save_load_is_atomic_and_cleans_temp_files() {
        let directory = TempDir::new("save-file");
        let path = directory.path().join("save.ogon");
        let (scene, ..) = populated_scene();
        let state = scene.snapshot_playtest(0.5, 2, 77).unwrap();
        state.save_to_file(&path).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            state.to_ogon_string().unwrap()
        );
        assert_eq!(PlaytestState::load_from_file(&path).unwrap(), state);
        assert_no_temp_files(directory.path());

        let mut other_scene = Scene::new();
        other_scene.spawn("other").unwrap();
        let other = other_scene.snapshot_playtest(0.0, 0, 0).unwrap();
        other.save_to_file(&path).unwrap();
        assert_eq!(PlaytestState::load_from_file(&path).unwrap(), other);
        assert_no_temp_files(directory.path());

        assert!(matches!(
            state.save_to_file(directory.path()),
            Err(GameSaveError::Io(_))
        ));
        assert_no_temp_files(directory.path());
        let missing = directory.path().join("missing.ogon");
        assert!(matches!(
            PlaytestState::load_from_file(&missing),
            Err(GameSaveError::Io(_))
        ));
        let invalid_utf8 = directory.path().join("invalid-utf8.ogon");
        fs::write(&invalid_utf8, [0xff_u8, 0xff]).unwrap();
        assert!(matches!(
            PlaytestState::load_from_file(&invalid_utf8),
            Err(GameSaveError::Io(_))
        ));
        let invalid_text = directory.path().join("invalid-text.ogon");
        fs::write(&invalid_text, "not a save {").unwrap();
        assert!(matches!(
            PlaytestState::load_from_file(&invalid_text),
            Err(GameSaveError::Ogon(_))
        ));
        assert_no_temp_files(directory.path());
    }

    #[test]
    fn playtest_runner_steps_active_objects_deterministically() {
        let (scene, player, platform) = populated_scene();
        let mut runner = PlaytestRunner::new(scene, 7).unwrap();
        assert_eq!(runner.seed(), 7);
        assert_eq!(runner.elapsed_seconds(), 0.0);
        assert_eq!(runner.step_count(), 0);
        runner.step_fixed(0.25).unwrap();
        runner.step_fixed(0.25).unwrap();
        assert_eq!(runner.elapsed_seconds(), 0.5);
        assert_eq!(runner.step_count(), 2);
        assert_eq!(
            runner.scene().get(player).unwrap().transform().position,
            Vec2 { x: 3.0, y: -2.875 }
        );
        let platform_object = runner.scene().get(platform).unwrap();
        assert_eq!(
            platform_object.transform().position,
            Vec2 { x: -4.0, y: 8.0 }
        );
        assert_eq!(platform_object.transform().rotation_radians, -1.5);

        let before_zero_dt = runner.scene().get(player).unwrap().transform().position;
        runner.step_fixed(0.0).unwrap();
        assert_eq!(runner.step_count(), 3);
        assert_eq!(runner.elapsed_seconds(), 0.5);
        assert_eq!(
            runner.scene().get(player).unwrap().transform().position,
            before_zero_dt
        );

        let (scene_a, ..) = populated_scene();
        let (scene_b, ..) = populated_scene();
        let mut a = PlaytestRunner::new(scene_a, 99).unwrap();
        let mut b = PlaytestRunner::new(scene_b, 99).unwrap();
        for dt in [0.016_f32, 0.033, 0.1, 0.25] {
            a.step_fixed(dt).unwrap();
            b.step_fixed(dt).unwrap();
        }
        assert_eq!(a, b);
        let snapshot_a = a.snapshot().unwrap();
        let snapshot_b = b.snapshot().unwrap();
        assert_eq!(snapshot_a, snapshot_b);
        assert_eq!(
            snapshot_a.to_ogon_string().unwrap(),
            snapshot_b.to_ogon_string().unwrap()
        );
        assert_eq!(snapshot_a.seed(), 99);
        assert_eq!(snapshot_a.step_count(), 4);
        assert_eq!(snapshot_a.scene(), a.scene());
    }

    #[test]
    #[allow(clippy::too_many_lines)] // Large deterministic test scenario preserves ordered setup/rejection checks.
    fn playtest_runner_rejects_invalid_input_and_limits_without_mutation() {
        let (scene, ..) = populated_scene();
        let mut runner = PlaytestRunner::new(scene.clone(), 5).unwrap();
        let before = runner.clone();
        for bad_dt in [f32::NAN, f32::NEG_INFINITY, -0.001] {
            assert!(matches!(
                runner.step_fixed(bad_dt),
                Err(GameSaveError::InvalidData(_))
            ));
            assert_eq!(runner, before);
        }
        assert!(matches!(
            runner.step_fixed(f32::INFINITY),
            Err(GameSaveError::InvalidData(_))
        ));
        assert!(matches!(
            runner.step_fixed(1.5),
            Err(GameSaveError::LimitExceeded(_))
        ));
        assert_eq!(runner, before);

        let max_steps = PlaytestState::new(scene.clone(), 0.0, MAX_PLAYTEST_STEPS, 5).unwrap();
        let mut limited = PlaytestRunner::new(scene.clone(), 0).unwrap();
        limited.restore(&max_steps).unwrap();
        let limited_before = limited.clone();
        assert!(matches!(
            limited.step_fixed(0.016),
            Err(GameSaveError::LimitExceeded(_))
        ));
        assert_eq!(limited, limited_before);

        let max_elapsed =
            PlaytestState::new(scene.clone(), MAX_PLAYTEST_ELAPSED_SECONDS, 1, 5).unwrap();
        limited.restore(&max_elapsed).unwrap();
        let limited_before = limited.clone();
        assert!(matches!(
            limited.step_fixed(0.016),
            Err(GameSaveError::LimitExceeded(_))
        ));
        assert_eq!(limited, limited_before);

        let mut overflow_scene = Scene::new();
        let first = overflow_scene.spawn("first").unwrap();
        let second = overflow_scene.spawn("second").unwrap();
        overflow_scene
            .get_mut(first)
            .unwrap()
            .set_velocity(Vec2 { x: 1.0, y: 0.0 });
        let second_object = overflow_scene.get_mut(second).unwrap();
        second_object.set_transform(Transform2D {
            position: Vec2 {
                x: f32::MAX,
                y: 0.0,
            },
            rotation_radians: 0.0,
            scale: Vec2 { x: 1.0, y: 1.0 },
        });
        second_object.set_velocity(Vec2 {
            x: f32::MAX,
            y: 0.0,
        });
        let mut overflow_runner = PlaytestRunner::new(overflow_scene, 1).unwrap();
        let overflow_before = overflow_runner.clone();
        assert!(matches!(
            overflow_runner.step_fixed(1.0),
            Err(GameSaveError::InvalidData(_))
        ));
        assert_eq!(overflow_runner, overflow_before);
        assert_eq!(
            overflow_runner
                .scene()
                .get(first)
                .unwrap()
                .transform()
                .position,
            Vec2::default()
        );

        runner.step_fixed(0.25).unwrap();
        let runner_before = runner.clone();
        let mut corrupt_scene = Scene::new();
        let corrupt_id = corrupt_scene.spawn("corrupt").unwrap();
        corrupt_scene
            .get_mut(corrupt_id)
            .unwrap()
            .set_transform(Transform2D {
                position: Vec2 {
                    x: f32::NAN,
                    y: 0.0,
                },
                rotation_radians: 0.0,
                scale: Vec2 { x: 1.0, y: 1.0 },
            });
        let corrupt_state = PlaytestState {
            scene: corrupt_scene,
            elapsed_seconds: 0.0,
            step_count: 0,
            seed: 1,
        };
        assert!(matches!(
            Scene::restore_playtest(&corrupt_state),
            Err(GameSaveError::Scene(SceneError::InvalidData(_)))
        ));
        assert!(runner.restore(&corrupt_state).is_err());
        assert_eq!(runner, runner_before);

        let mut invalid_scene = Scene::new();
        let invalid_id = invalid_scene.spawn("nan").unwrap();
        invalid_scene
            .get_mut(invalid_id)
            .unwrap()
            .set_transform(Transform2D {
                position: Vec2 {
                    x: f32::NAN,
                    y: 0.0,
                },
                rotation_radians: 0.0,
                scale: Vec2 { x: 1.0, y: 1.0 },
            });
        assert!(matches!(
            PlaytestRunner::new(invalid_scene, 1),
            Err(GameSaveError::Scene(SceneError::InvalidData(_)))
        ));
    }

    #[test]
    fn playtest_snapshot_ogon_round_trip_continues_deterministically() {
        let (scene, ..) = populated_scene();
        let dt_sequence = [0.016_f32, 0.016, 0.032, 0.1];
        let mut control = PlaytestRunner::new(scene.clone(), 123).unwrap();
        for dt in dt_sequence {
            control.step_fixed(dt).unwrap();
        }

        let mut interrupted = PlaytestRunner::new(scene.clone(), 123).unwrap();
        for dt in &dt_sequence[..2] {
            interrupted.step_fixed(*dt).unwrap();
        }
        let snapshot = interrupted.snapshot().unwrap();
        let text = snapshot.to_ogon_string().unwrap();
        let loaded = PlaytestState::from_ogon_string(&text).unwrap();
        assert_eq!(loaded, snapshot);
        assert_eq!(
            Scene::restore_playtest(&loaded).unwrap(),
            snapshot.scene().clone()
        );

        let mut restored = PlaytestRunner::new(Scene::new(), 0).unwrap();
        restored.restore(&loaded).unwrap();
        assert_eq!(restored, interrupted);
        for dt in &dt_sequence[2..] {
            restored.step_fixed(*dt).unwrap();
        }
        assert_eq!(restored, control);
        let final_control = control.snapshot().unwrap();
        let final_restored = restored.snapshot().unwrap();
        assert_eq!(final_restored, final_control);
        assert_eq!(
            final_restored.to_ogon_string().unwrap(),
            final_control.to_ogon_string().unwrap()
        );
        assert_eq!(
            PlaytestState::from_ogon_string(&final_restored.to_ogon_string().unwrap()).unwrap(),
            final_restored
        );
    }
}
