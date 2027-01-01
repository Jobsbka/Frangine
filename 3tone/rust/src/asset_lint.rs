//! Read-only asset/scene validation ("lint") used by the editor CLI tools.
//!
//! The module is the engine-side implementation of `TOOL-001`: it parses
//! native scenes ([`crate::native_scene::NativeScene`]) and native assets
//! ([`crate::native_asset::NativeAsset`]) through their strict parsers, then
//! runs additional structural and cross-reference checks that are reported as
//! deterministic, sorted diagnostics.
//!
//! Contracts:
//!
//! - input files are never modified;
//! - files larger than [`MAX_LINT_FILE_BYTES`] are rejected with a
//!   `file-too-large` diagnostic;
//! - JSON is parsed only through the engine's strict `json` reader, so unknown
//!   fields, duplicate keys, malformed numbers, and non-finite values produce
//!   diagnostics with a stable code and field path;
//! - a [`Report`] is deterministic: diagnostics are sorted by
//!   `(path, code, message)` and counts use [`std::collections::BTreeMap`]
//!   order;
//! - file I/O failures (missing path, permissions, invalid UTF-8) are returned
//!   as typed [`LintError`] values; validation/lint failures are represented by
//!   a successful [`Report`] with `ok == false` and non-empty `errors`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::animation::LoopMode;
use crate::environment_kit::{
    build_module, KitAnchorKind, KitCollider, SceneLayer, MAX_KIT_OBJECTS,
};
use crate::json::{self, JsonError, Value as Json};
use crate::native_asset::{
    NativeAsset, NativeAssetError, MAX_NATIVE_ANIMATIONS, MAX_NATIVE_EVENTS, MAX_NATIVE_INDICES,
    MAX_NATIVE_JOINTS, MAX_NATIVE_KEYS_PER_TRACK, MAX_NATIVE_MATERIALS,
    MAX_NATIVE_MATERIAL_PARAMETERS, MAX_NATIVE_MATERIAL_TEXTURES, MAX_NATIVE_METADATA_ENTRIES,
    MAX_NATIVE_SUBMESHES, MAX_NATIVE_TRACKS, MAX_NATIVE_VERTICES, NATIVE_ASSET_VERSION,
};
use crate::native_scene::{
    NativeScene, NativeSceneError, MAX_SCENE_DYNAMICS, MAX_SCENE_LIGHTS, MAX_SCENE_MATERIALS,
    MAX_SCENE_PARTICLES, MAX_SCENE_WATERS, SCENE_FORMAT, SCENE_VERSION,
};

/// Version of the lint report JSON schema produced by this module.
pub const REPORT_VERSION: u32 = 1;
/// Maximum accepted input file size in bytes (64 MiB).
pub const MAX_LINT_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of diagnostics kept per severity before truncation.
const MAX_DIAGNOSTICS: usize = 512;

/// Kind of document accepted by the asset linter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AssetKind {
    /// Native scene/location document (`3tone.native_scene` v1).
    Scene,
    /// Native asset document (mesh/skeleton/skin/animation schema v1).
    Native,
}

impl AssetKind {
    /// Stable schema string used in the JSON report (`"scene"` / `"native"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scene => "scene",
            Self::Native => "native",
        }
    }

    /// Human-readable Russian label used by the CLI text report.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Scene => "сцена",
            Self::Native => "native-ассет",
        }
    }
}

/// One lint diagnostic with a stable code, field path and Russian message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Diagnostic {
    /// Stable machine-readable diagnostic code (for example `broken-reference`).
    pub code: String,
    /// Field or document path (for example `mesh.submeshes[0].material` or `$`).
    pub path: String,
    /// Human-readable diagnostic message.
    pub message: String,
}

impl Diagnostic {
    fn new(code: &str, path: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.to_owned(),
            path: path.into(),
            message: message.into(),
        }
    }
}

/// Deterministic ordered counters included in every report.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Counts {
    entries: BTreeMap<String, usize>,
}

impl Counts {
    /// Create an empty counter map.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set a counter value.
    pub fn insert(&mut self, name: impl Into<String>, value: usize) {
        self.entries.insert(name.into(), value);
    }

    /// Look up a counter by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<usize> {
        self.entries.get(name).copied()
    }

    /// Iterate counters in lexicographic key order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, usize)> {
        self.entries
            .iter()
            .map(|(key, value)| (key.as_str(), *value))
    }

    /// Return `true` when no counters are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Complete lint result for one input file.
///
/// `ok` is `true` exactly when [`Self::errors`] is empty; warnings do not make
/// a report fail.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Report {
    /// Report schema version ([`REPORT_VERSION`]).
    pub version: u32,
    /// `true` when no error diagnostics were found.
    pub ok: bool,
    /// Kind of the validated document.
    pub kind: AssetKind,
    /// Input file name as passed by the caller.
    pub file: String,
    /// Deterministic entity and diagnostic counters.
    pub counts: Counts,
    /// Error diagnostics sorted by `(path, code, message)`.
    pub errors: Vec<Diagnostic>,
    /// Warning diagnostics sorted by `(path, code, message)`.
    pub warnings: Vec<Diagnostic>,
}

impl Report {
    /// Serialize the report into a strict [`json::Value`] tree.
    pub fn to_json_value(&self) -> Result<Json, JsonError> {
        let mut object = Json::object();
        object.insert("version", Json::number(f64::from(self.version))?)?;
        object.insert("ok", Json::Bool(self.ok))?;
        object.insert("kind", Json::string(self.kind.as_str()))?;
        object.insert("file", Json::string(&self.file))?;
        let mut counts = Json::object();
        for (name, value) in self.counts.iter() {
            counts.insert(name, Json::number(value as f64)?)?;
        }
        object.insert("counts", counts)?;
        let errors = self
            .errors
            .iter()
            .map(diagnostic_to_json)
            .collect::<Result<Vec<_>, _>>()?;
        object.insert("errors", Json::Array(errors))?;
        let warnings = self
            .warnings
            .iter()
            .map(diagnostic_to_json)
            .collect::<Result<Vec<_>, _>>()?;
        object.insert("warnings", Json::Array(warnings))?;
        Ok(object)
    }

    /// Serialize the report as compact strict JSON text.
    pub fn to_json_string(&self) -> Result<String, JsonError> {
        json::to_string(&self.to_json_value()?)
    }

    /// Format the report as deterministic Russian text for stdout.
    #[must_use]
    pub fn human_summary(&self) -> String {
        let mut output = String::new();
        let label = self.kind.label_ru();
        if self.ok {
            let _ = writeln!(
                output,
                "{label} {}: проверка пройдена (предупреждений — {})",
                self.file,
                self.warnings.len()
            );
        } else {
            let _ = writeln!(
                output,
                "{label} {}: проверка не пройдена (ошибок — {}, предупреждений — {})",
                self.file,
                self.errors.len(),
                self.warnings.len()
            );
        }
        for diagnostic in &self.errors {
            let _ = writeln!(
                output,
                "  ошибка [{}] {}: {}",
                diagnostic.code, diagnostic.path, diagnostic.message
            );
        }
        for diagnostic in &self.warnings {
            let _ = writeln!(
                output,
                "  предупреждение [{}] {}: {}",
                diagnostic.code, diagnostic.path, diagnostic.message
            );
        }
        output.truncate(output.trim_end().len());
        output
    }
}

fn diagnostic_to_json(diagnostic: &Diagnostic) -> Result<Json, JsonError> {
    let mut object = Json::object();
    object.insert("code", Json::string(&diagnostic.code))?;
    object.insert("path", Json::string(&diagnostic.path))?;
    object.insert("message", Json::string(&diagnostic.message))?;
    Ok(object)
}

/// Typed error for failures that prevent producing a lint report at all.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LintError {
    /// The input file could not be opened, read, or decoded as UTF-8.
    Io {
        /// Input path as passed by the caller.
        path: String,
        /// Underlying I/O or UTF-8 error description.
        message: String,
    },
}

impl fmt::Display for LintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => {
                write!(f, "не удалось прочитать {path}: {message}")
            }
        }
    }
}

impl std::error::Error for LintError {}

#[derive(Default)]
struct Findings {
    errors: Vec<Diagnostic>,
    warnings: Vec<Diagnostic>,
    errors_truncated: bool,
    warnings_truncated: bool,
    counts: Counts,
}

impl Findings {
    fn error(&mut self, code: &str, path: impl Into<String>, message: impl Into<String>) {
        if self.errors.len() < MAX_DIAGNOSTICS {
            self.errors.push(Diagnostic::new(code, path, message));
        } else {
            self.errors_truncated = true;
        }
    }

    fn warning(&mut self, code: &str, path: impl Into<String>, message: impl Into<String>) {
        if self.warnings.len() < MAX_DIAGNOSTICS {
            self.warnings.push(Diagnostic::new(code, path, message));
        } else {
            self.warnings_truncated = true;
        }
    }

    fn finish(mut self, kind: AssetKind, file: String) -> Report {
        self.counts.insert("errors", 0);
        self.counts.insert("warnings", 0);
        finalize_list(&mut self.errors, self.errors_truncated, "ошибок");
        finalize_list(
            &mut self.warnings,
            self.warnings_truncated,
            "предупреждений",
        );
        let errors = self.errors.len();
        let warnings = self.warnings.len();
        self.counts.insert("errors", errors);
        self.counts.insert("warnings", warnings);
        Report {
            version: REPORT_VERSION,
            ok: errors == 0,
            kind,
            file,
            counts: self.counts,
            errors: self.errors,
            warnings: self.warnings,
        }
    }
}

fn finalize_list(items: &mut Vec<Diagnostic>, truncated: bool, label: &str) {
    items.sort_by(|left, right| {
        (&left.path, &left.code, &left.message).cmp(&(&right.path, &right.code, &right.message))
    });
    if truncated {
        if items.len() >= MAX_DIAGNOSTICS {
            items.truncate(MAX_DIAGNOSTICS - 1);
        }
        items.push(Diagnostic::new(
            "diagnostics-truncated",
            "$",
            format!("список диагностик усечён (лимит {MAX_DIAGNOSTICS}, {label})"),
        ));
    }
}

/// Lint a native scene from UTF-8 text without touching the file system.
#[must_use]
pub fn lint_scene_text(file: &str, text: &str) -> Report {
    lint_text_with_limit(AssetKind::Scene, file, text, MAX_LINT_FILE_BYTES)
}

/// Lint a native asset from UTF-8 text without touching the file system.
#[must_use]
pub fn lint_native_text(file: &str, text: &str) -> Report {
    lint_text_with_limit(AssetKind::Native, file, text, MAX_LINT_FILE_BYTES)
}

/// Read and lint a native scene file. The file is never modified.
pub fn lint_scene_file(path: &Path) -> Result<Report, LintError> {
    lint_file(path, AssetKind::Scene)
}

/// Read and lint a native asset file. The file is never modified.
pub fn lint_native_file(path: &Path) -> Result<Report, LintError> {
    lint_file(path, AssetKind::Native)
}

/// Read and lint a document of the given kind from disk.
///
/// Only I/O and UTF-8 failures return [`LintError`]. A file larger than
/// [`MAX_LINT_FILE_BYTES`] yields an `ok == false` report with the
/// `file-too-large` diagnostic.
pub fn lint_file(path: &Path, kind: AssetKind) -> Result<Report, LintError> {
    let file = path.to_string_lossy().into_owned();
    match read_limited(path, MAX_LINT_FILE_BYTES)? {
        LimitedRead::Data(data) => {
            let text = String::from_utf8(data).map_err(|_| LintError::Io {
                path: file.clone(),
                message: "файл не является корректным UTF-8".into(),
            })?;
            Ok(lint_text_with_limit(
                kind,
                &file,
                &text,
                MAX_LINT_FILE_BYTES,
            ))
        }
        LimitedRead::TooLarge { actual_bytes } => Ok(too_large_report(
            kind,
            file,
            actual_bytes,
            MAX_LINT_FILE_BYTES,
        )),
    }
}

enum LimitedRead {
    Data(Vec<u8>),
    TooLarge { actual_bytes: Option<u64> },
}

fn read_limited(path: &Path, max_bytes: usize) -> Result<LimitedRead, LintError> {
    let display = path.to_string_lossy().into_owned();
    let io_error = |error: std::io::Error| LintError::Io {
        path: display.clone(),
        message: error.to_string(),
    };
    let file = File::open(path).map_err(io_error)?;
    let actual_bytes = file.metadata().ok().map(|metadata| metadata.len());
    let mut buffer = Vec::new();
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let mut limited = file.take(limit.saturating_add(1));
    limited.read_to_end(&mut buffer).map_err(io_error)?;
    if buffer.len() > max_bytes {
        Ok(LimitedRead::TooLarge { actual_bytes })
    } else {
        Ok(LimitedRead::Data(buffer))
    }
}

fn too_large_message(actual_bytes: Option<u64>, limit: usize) -> String {
    match actual_bytes {
        Some(size) => format!("размер файла {size} байт превышает лимит {limit} байт"),
        None => format!("размер файла превышает лимит {limit} байт"),
    }
}

fn too_large_report(
    kind: AssetKind,
    file: String,
    actual_bytes: Option<u64>,
    limit: usize,
) -> Report {
    let mut findings = Findings::default();
    findings.error(
        "file-too-large",
        "$",
        too_large_message(actual_bytes, limit),
    );
    findings.finish(kind, file)
}

fn lint_text_with_limit(kind: AssetKind, file: &str, text: &str, max_bytes: usize) -> Report {
    let mut findings = Findings::default();
    if text.len() > max_bytes {
        findings.error(
            "file-too-large",
            "$",
            too_large_message(Some(text.len() as u64), max_bytes),
        );
        return findings.finish(kind, file.to_owned());
    }
    match kind {
        AssetKind::Scene => lint_scene_into(&mut findings, text),
        AssetKind::Native => lint_native_into(&mut findings, text),
    }
    findings.finish(kind, file.to_owned())
}

fn lint_scene_into(findings: &mut Findings, text: &str) {
    if let Err(error) = json::parse(text) {
        if error == JsonError::NonFinite {
            findings.error(
                "non-finite",
                "$",
                "числовое значение NaN/Inf недопустимо в JSON сцены",
            );
        } else {
            findings.error("json-syntax", "$", format!("ошибка JSON сцены: {error}"));
        }
        return;
    }
    let scene = match NativeScene::from_json_str(text) {
        Ok(scene) => scene,
        Err(error) => {
            let (code, path) = scene_error_code(&error);
            findings.error(code, path, error.to_string());
            return;
        }
    };
    lint_scene_struct(findings, &scene);
}

fn lint_native_into(findings: &mut Findings, text: &str) {
    let asset = match NativeAsset::from_json_str(text) {
        Ok(asset) => asset,
        Err(error) => {
            let (code, path) = native_error_code(&error);
            findings.error(code, path, error.to_string());
            return;
        }
    };
    lint_native_struct(findings, &asset);
}

fn scene_error_code(error: &NativeSceneError) -> (&'static str, String) {
    match error {
        NativeSceneError::Json(_) => ("json-syntax", "$".into()),
        NativeSceneError::UnsupportedFormat(_) => ("unsupported-format", "format".into()),
        NativeSceneError::UnsupportedVersion(_) => ("unsupported-version", "version".into()),
        NativeSceneError::MissingField(path) => ("missing-field", path.clone()),
        NativeSceneError::UnknownField(path) => ("unknown-field", path.clone()),
        NativeSceneError::WrongType(path) => ("wrong-type", path.clone()),
        NativeSceneError::InvalidName(_) => ("invalid-name", "name".into()),
        NativeSceneError::InvalidId(_) => ("invalid-id", "scene".into()),
        NativeSceneError::InvalidNumber(_) => ("invalid-number", "scene".into()),
        NativeSceneError::InvalidTransform(_) => ("invalid-transform", "objects".into()),
        NativeSceneError::InvalidParams(_) => ("invalid-params", "objects".into()),
        NativeSceneError::InvalidMaterial(_) => ("invalid-material", "materials".into()),
        NativeSceneError::InvalidCollider(_) => ("invalid-collider", "objects".into()),
        NativeSceneError::InvalidLayer(_) => ("invalid-layer", "objects".into()),
        NativeSceneError::UnknownModule(_) => ("unknown-module", "objects".into()),
        NativeSceneError::UnknownMaterial(_) => ("unknown-material", "scene".into()),
        NativeSceneError::UnknownTextureKind(_) => ("unknown-texture-kind", "materials".into()),
        NativeSceneError::InvalidLight(_) => ("invalid-light", "lights".into()),
        NativeSceneError::InvalidParticle(_) => ("invalid-particle", "particles".into()),
        NativeSceneError::InvalidTerrain(_) => ("invalid-terrain", "terrain".into()),
        NativeSceneError::InvalidSky(_) => ("invalid-sky", "sky".into()),
        NativeSceneError::InvalidLighting(_) => ("invalid-lighting", "lighting".into()),
        NativeSceneError::InvalidWater(_) => ("invalid-water", "waters".into()),
        NativeSceneError::InvalidDynamic(_) => ("invalid-dynamic", "dynamics".into()),
        NativeSceneError::LimitExceeded(_) => ("limit-exceeded", "scene".into()),
        NativeSceneError::EmptyScene => ("empty-scene", "objects".into()),
        NativeSceneError::Kit(_) => ("kit-error", "scene".into()),
    }
}

fn native_error_code(error: &NativeAssetError) -> (&'static str, String) {
    match error {
        NativeAssetError::Json(JsonError::NonFinite) => ("non-finite", "$".into()),
        NativeAssetError::Json(_) => ("json-syntax", "$".into()),
        NativeAssetError::UnsupportedVersion(_) => ("unsupported-version", "schema_version".into()),
        NativeAssetError::MissingField(path) => ("missing-field", path.clone()),
        NativeAssetError::UnknownField(path) => ("unknown-field", path.clone()),
        NativeAssetError::InvalidType { path, .. } => ("wrong-type", path.clone()),
        NativeAssetError::InvalidValue { path, .. } => ("invalid-value", path.clone()),
        NativeAssetError::LimitExceeded { .. } => ("limit-exceeded", "asset".into()),
        NativeAssetError::NonFinite { path } => ("non-finite", path.clone()),
        NativeAssetError::DuplicateId { kind, .. } => ("duplicate-id", (*kind).to_owned()),
        NativeAssetError::BrokenReference { from, .. } => ("broken-reference", from.clone()),
        NativeAssetError::InvalidSkeleton(_) => ("invalid-skeleton", "skeleton".into()),
        NativeAssetError::InvalidSkin(_) => ("invalid-skin", "skin".into()),
        NativeAssetError::InvalidAnimation(_) => ("invalid-animation", "animations".into()),
        NativeAssetError::InvalidMotor { path } => ("invalid-motor", path.clone()),
        NativeAssetError::Fbx(_) => ("fbx-error", "$".into()),
    }
}

fn lint_scene_struct(findings: &mut Findings, scene: &NativeScene) {
    findings.counts.insert("materials", scene.materials.len());
    findings.counts.insert("objects", scene.objects.len());
    findings.counts.insert("lights", scene.lights.len());
    findings.counts.insert("particles", scene.particles.len());
    findings.counts.insert("waters", scene.waters.len());
    findings.counts.insert("dynamics", scene.dynamics.len());

    let declared: BTreeSet<_> = scene.materials.iter().map(|material| material.id).collect();
    let mut seen_ids: BTreeMap<String, &'static str> = BTreeMap::new();

    for (index, object) in scene.objects.iter().enumerate() {
        record_scene_id(findings, &mut seen_ids, "objects", index, &object.id);
        if let Some(material) = object.material {
            if !declared.contains(&material) {
                findings.error(
                    "undeclared-material",
                    format!("objects[{index}].material"),
                    format!(
                        "объект '{}' ссылается на недекларированный материал '{}'",
                        object.id,
                        material.id()
                    ),
                );
            }
        }
        if object.id.is_empty() {
            findings.error(
                "empty-name",
                format!("objects[{index}].id"),
                "пустой id объекта",
            );
        }
    }
    for (index, light) in scene.lights.iter().enumerate() {
        record_scene_id(findings, &mut seen_ids, "lights", index, &light.id);
        if light.id.is_empty() {
            findings.error(
                "empty-name",
                format!("lights[{index}].id"),
                "пустой id света",
            );
        }
        if !light.position.iter().all(|value| value.is_finite())
            || !light.color.iter().all(|value| value.is_finite())
            || !light.range.is_finite()
            || !light.intensity.is_finite()
        {
            findings.error(
                "non-finite",
                format!("lights[{index}]"),
                format!("свет '{}' содержит неконечные числа", light.id),
            );
        }
    }
    for (index, particle) in scene.particles.iter().enumerate() {
        record_scene_id(findings, &mut seen_ids, "particles", index, &particle.id);
        if particle.id.is_empty() {
            findings.error(
                "empty-name",
                format!("particles[{index}].id"),
                "пустой id эмиттера частиц",
            );
        }
    }
    for (index, water) in scene.waters.iter().enumerate() {
        record_scene_id(findings, &mut seen_ids, "waters", index, &water.id);
    }
    for (index, dynamic) in scene.dynamics.iter().enumerate() {
        record_scene_id(findings, &mut seen_ids, "dynamics", index, &dynamic.id);
    }
}

fn record_scene_id(
    findings: &mut Findings,
    seen: &mut BTreeMap<String, &'static str>,
    section: &'static str,
    index: usize,
    id: &str,
) {
    if let Some(previous) = seen.get(id) {
        if *previous != section {
            findings.warning(
                "duplicate-id",
                format!("{section}[{index}].id"),
                format!("идентификатор '{id}' уже используется в разделе {previous}"),
            );
        }
    } else {
        seen.insert(id.to_owned(), section);
    }
}

fn lint_native_struct(findings: &mut Findings, asset: &NativeAsset) {
    findings.counts.insert("materials", asset.materials.len());
    findings.counts.insert("animations", asset.animations.len());
    findings.counts.insert("metadata", asset.metadata.len());
    lint_native_materials(findings, asset);
    if let Some(mesh) = &asset.mesh {
        lint_native_mesh(findings, asset, mesh);
    }
    lint_native_skeleton(findings, asset);
    lint_native_skin(findings, asset);
    lint_native_animations(findings, asset);
}

fn lint_native_materials(findings: &mut Findings, asset: &NativeAsset) {
    let mut names: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, material) in asset.materials.iter().enumerate() {
        if material.name.is_empty() {
            findings.error(
                "empty-name",
                format!("materials[{index}].name"),
                format!("материал '{}' имеет пустое имя", material.id),
            );
        }
        if let Some(previous) = names.get(material.name.as_str()) {
            findings.error(
                "duplicate-name",
                format!("materials[{index}].name"),
                format!(
                    "имя материала '{}' уже используется materials[{previous}]",
                    material.name
                ),
            );
        } else {
            names.insert(material.name.as_str(), index);
        }
        for (name, value) in &material.parameters {
            if !value.is_finite() {
                findings.error(
                    "non-finite",
                    format!("materials[{index}].parameters.{name}"),
                    format!("параметр '{name}' материала '{}' не конечен", material.id),
                );
            }
        }
    }
}

fn lint_native_mesh(
    findings: &mut Findings,
    asset: &NativeAsset,
    mesh: &crate::native_asset::NativeMesh,
) {
    findings.counts.insert("vertices", mesh.vertices.len());
    findings.counts.insert("indices", mesh.indices.len());
    findings.counts.insert("submeshes", mesh.submeshes.len());
    check_mesh_finiteness(findings, mesh);
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        findings.error(
            "empty-geometry",
            "mesh",
            format!(
                "геометрия пуста: вершин {}, индексов {}",
                mesh.vertices.len(),
                mesh.indices.len()
            ),
        );
    }
    if mesh.indices.len() % 3 != 0 {
        findings.error(
            "invalid-index-count",
            "mesh.indices",
            format!("число индексов {} не кратно трём", mesh.indices.len()),
        );
    } else if !mesh.indices.is_empty() {
        lint_native_triangles(findings, mesh);
    }
    lint_native_submeshes(findings, asset, mesh);
}

fn check_mesh_finiteness(findings: &mut Findings, mesh: &crate::native_asset::NativeMesh) {
    for (index, vertex) in mesh.vertices.iter().enumerate() {
        if !vertex.iter().all(|value| value.is_finite()) {
            findings.error(
                "non-finite",
                format!("mesh.vertices[{index}]"),
                "вершина содержит NaN/Inf",
            );
        }
    }
    for (index, uv) in mesh.uvs.iter().enumerate() {
        if !uv.iter().all(|value| value.is_finite()) {
            findings.error(
                "non-finite",
                format!("mesh.uvs[{index}]"),
                "UV содержит NaN/Inf",
            );
        }
    }
    if let Some(normals) = &mesh.normals {
        for (index, normal) in normals.iter().enumerate() {
            if !normal.iter().all(|value| value.is_finite()) {
                findings.error(
                    "non-finite",
                    format!("mesh.normals[{index}]"),
                    "нормаль содержит NaN/Inf",
                );
            }
        }
    }
}

fn lint_native_triangles(findings: &mut Findings, mesh: &crate::native_asset::NativeMesh) {
    let mut referenced = vec![false; mesh.vertices.len()];
    for (triangle, chunk) in mesh.indices.chunks_exact(3).enumerate() {
        let (first, second, third) = (chunk[0], chunk[1], chunk[2]);
        for index in [first, second, third] {
            if let Ok(slot) = usize::try_from(index) {
                if let Some(flag) = referenced.get_mut(slot) {
                    *flag = true;
                }
            }
        }
        let offset = triangle.saturating_mul(3);
        if first == second || second == third || first == third {
            findings.error(
                "degenerate-triangle",
                format!("mesh.indices[{offset}]"),
                format!(
                    "треугольник {triangle} вырожден: повторяются вершины ({first},{second},{third})"
                ),
            );
            continue;
        }
        if is_zero_area_triangle(mesh, first, second, third) {
            findings.warning(
                "zero-area-triangle",
                format!("mesh.indices[{offset}]"),
                format!("треугольник {triangle} имеет нулевую площадь"),
            );
        }
    }
    let unused = referenced.iter().filter(|flag| !**flag).count();
    if unused > 0 {
        findings.warning(
            "unused-vertex",
            "mesh.vertices",
            format!("вершин не используется в индексах: {unused}"),
        );
    }
}

fn is_zero_area_triangle(
    mesh: &crate::native_asset::NativeMesh,
    first: u32,
    second: u32,
    third: u32,
) -> bool {
    let vertex = |index: u32| -> Option<[f64; 3]> {
        let slot = usize::try_from(index).ok()?;
        let value = mesh.vertices.get(slot)?;
        Some([
            f64::from(value[0]),
            f64::from(value[1]),
            f64::from(value[2]),
        ])
    };
    let (Some(a), Some(b), Some(c)) = (vertex(first), vertex(second), vertex(third)) else {
        return false;
    };
    let edge1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let edge2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        edge1[1] * edge2[2] - edge1[2] * edge2[1],
        edge1[2] * edge2[0] - edge1[0] * edge2[2],
        edge1[0] * edge2[1] - edge1[1] * edge2[0],
    ];
    let length_squared = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    length_squared == 0.0
}

fn lint_native_submeshes(
    findings: &mut Findings,
    asset: &NativeAsset,
    mesh: &crate::native_asset::NativeMesh,
) {
    let mut used_materials: BTreeSet<&str> = BTreeSet::new();
    for submesh in &mesh.submeshes {
        used_materials.insert(submesh.material.as_str());
    }
    if mesh.submeshes.is_empty() && !mesh.indices.is_empty() && !asset.materials.is_empty() {
        findings.warning(
            "no-submeshes",
            "mesh.submeshes",
            "в меше есть треугольники и материалы, но нет подмешей",
        );
    }
    if !mesh.submeshes.is_empty() {
        let mut previous_end: usize = 0;
        for (index, submesh) in mesh.submeshes.iter().enumerate() {
            let start = usize::try_from(submesh.index_start).unwrap_or(usize::MAX);
            if start > previous_end {
                findings.warning(
                    "uncovered-indices",
                    format!("mesh.submeshes[{index}].index_start"),
                    format!("индексы {previous_end}..{start} не покрыты подмешами"),
                );
            }
            let count = usize::try_from(submesh.index_count).unwrap_or(0);
            previous_end = start.saturating_add(count);
        }
        if previous_end < mesh.indices.len() {
            findings.warning(
                "uncovered-indices",
                "mesh.submeshes",
                format!(
                    "хвост индексов {previous_end}..{} не покрыт подмешами",
                    mesh.indices.len()
                ),
            );
        }
    }
    for (index, material) in asset.materials.iter().enumerate() {
        if !used_materials.contains(material.id.as_str()) {
            findings.warning(
                "unused-material",
                format!("materials[{index}].id"),
                format!("материал '{}' не используется подмешами", material.id),
            );
        }
    }
}

fn lint_native_skeleton(findings: &mut Findings, asset: &NativeAsset) {
    let Some(skeleton) = &asset.skeleton else {
        return;
    };
    findings.counts.insert("joints", skeleton.joints.len());
    let mut names: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, joint) in skeleton.joints.iter().enumerate() {
        if joint.name.is_empty() {
            findings.error(
                "empty-name",
                format!("skeleton.joints[{index}].name"),
                "сустав имеет пустое имя",
            );
        }
        if let Some(previous) = names.get(joint.name.as_str()) {
            findings.error(
                "duplicate-joint-name",
                format!("skeleton.joints[{index}].name"),
                format!(
                    "имя сустава '{}' уже используется skeleton.joints[{previous}]",
                    joint.name
                ),
            );
        } else {
            names.insert(joint.name.as_str(), index);
        }
    }
    if asset.skin.is_none() {
        findings.warning(
            "skeleton-without-skin",
            "skeleton",
            "скелет объявлен без секции skin",
        );
    }
}

fn lint_native_skin(findings: &mut Findings, asset: &NativeAsset) {
    let Some(skin) = &asset.skin else {
        return;
    };
    findings.counts.insert("skin_weights", skin.weights.len());
    findings.counts.insert("weights", skin.weights.len());
    for (vertex, weight) in skin.weights.iter().enumerate() {
        if !weight.weights.iter().all(|value| value.is_finite()) {
            findings.error(
                "non-finite",
                format!("skin.weights[{vertex}].weights"),
                "вес скиннинга не конечен",
            );
        }
    }
}

fn lint_native_animations(findings: &mut Findings, asset: &NativeAsset) {
    let mut names: BTreeMap<String, usize> = BTreeMap::new();
    let mut tracks = 0_usize;
    for (index, animation) in asset.animations.iter().enumerate() {
        tracks = tracks.saturating_add(animation.clip.tracks().len());
        let name = animation.clip.name();
        if name.is_empty() {
            findings.error(
                "empty-name",
                format!("animations[{index}].name"),
                format!("анимация '{}' имеет пустое имя", animation.id),
            );
        }
        if let Some(previous) = names.get(name) {
            findings.error(
                "duplicate-name",
                format!("animations[{index}].name"),
                format!("имя анимации '{name}' уже используется animations[{previous}]"),
            );
        } else {
            names.insert(name.to_owned(), index);
        }
        if asset.skeleton.is_none() {
            findings.warning(
                "animations-without-skeleton",
                format!("animations[{index}]"),
                "анимация объявлена без скелета",
            );
        }
    }
    findings.counts.insert("tracks", tracks);
}

/// Version of the inspection report JSON schema produced by this module.
pub const INSPECT_VERSION: u32 = 1;

/// Schema identifier reported for native asset inspections.
pub const NATIVE_SCHEMA: &str = "native_asset";

/// Typed error for failures that prevent producing an inspection report.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InspectError {
    /// The input file could not be opened, read, or decoded as UTF-8.
    Io {
        /// Input path as passed by the caller.
        path: String,
        /// Underlying I/O or UTF-8 error description.
        message: String,
    },
}

impl fmt::Display for InspectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "не удалось прочитать {path}: {message}"),
        }
    }
}

impl std::error::Error for InspectError {}

impl From<LintError> for InspectError {
    fn from(error: LintError) -> Self {
        match error {
            LintError::Io { path, message } => Self::Io { path, message },
        }
    }
}

/// Deterministic mesh counters for a native asset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeMeshSummary {
    /// Whether a mesh section is present.
    pub present: bool,
    /// Vertex count.
    pub vertices: usize,
    /// UV coordinate count.
    pub uvs: usize,
    /// Whether normals are present.
    pub has_normals: bool,
    /// Normal count.
    pub normals: usize,
    /// Index count.
    pub indices: usize,
    /// Triangle count (`indices / 3`).
    pub triangles: usize,
    /// Submesh range count.
    pub submeshes: usize,
}

/// Deterministic skeleton counters for a native asset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeSkeletonSummary {
    /// Whether a skeleton section is present.
    pub present: bool,
    /// Joint count.
    pub joints: usize,
    /// Joints participating in deformation.
    pub deform_joints: usize,
    /// Socket joints.
    pub socket_joints: usize,
    /// Joints with enabled limits.
    pub limits_enabled: usize,
}

/// Deterministic skin counters for a native asset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeSkinSummary {
    /// Whether a skin section is present.
    pub present: bool,
    /// Skinning mode (`"lbs"` or `"dual_quaternion"`).
    pub mode: Option<String>,
    /// Weighted vertex count.
    pub weights: usize,
    /// Active influence slots across all vertices.
    pub total_influences: usize,
    /// Maximum active influences on one vertex.
    pub max_influences: usize,
}

/// Deterministic material summary for a native asset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeMaterialSummary {
    /// Material identifier.
    pub id: String,
    /// Human-readable material name.
    pub name: String,
    /// Optional shader identifier.
    pub shader: Option<String>,
    /// Scalar parameter count.
    pub parameters: usize,
    /// Texture binding count.
    pub textures: usize,
}

/// Deterministic animation clip summary for a native asset.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeAnimationSummary {
    /// Animation identifier.
    pub id: String,
    /// Clip name.
    pub name: String,
    /// Loop policy (`"clamp"`, `"loop"`, `"ping_pong"`).
    pub loop_mode: String,
    /// Clip duration in seconds.
    pub duration: f64,
    /// Track count.
    pub tracks: usize,
    /// Total key count across tracks.
    pub keys: usize,
    /// Event marker count.
    pub events: usize,
}

/// Complete deterministic summary of a native asset.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeInspection {
    /// Asset identifier.
    pub id: String,
    /// Human-readable asset name.
    pub name: String,
    /// Mesh counters.
    pub mesh: NativeMeshSummary,
    /// Skeleton counters.
    pub skeleton: NativeSkeletonSummary,
    /// Skin counters.
    pub skin: NativeSkinSummary,
    /// Materials in declaration order.
    pub materials: Vec<NativeMaterialSummary>,
    /// Animation clips in declaration order.
    pub animations: Vec<NativeAnimationSummary>,
    /// Total track count across all clips.
    pub total_tracks: usize,
    /// Total key count across all clips.
    pub total_keys: usize,
    /// Total event marker count across all clips.
    pub total_events: usize,
    /// Longest clip duration in seconds (zero without clips).
    pub max_duration: f64,
}

/// Collider breakdown for a native scene.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SceneColliderSummary {
    /// Total object colliders.
    pub total: usize,
    /// Box colliders.
    pub boxes: usize,
    /// Sphere colliders.
    pub spheres: usize,
}

/// Derived module anchor breakdown for a native scene.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SceneAnchorSummary {
    /// Total anchors emitted by object modules.
    pub total: usize,
    /// Light anchors.
    pub light: usize,
    /// Particle emitter anchors.
    pub particles: usize,
    /// Interaction anchors.
    pub interaction: usize,
    /// Generic socket anchors.
    pub socket: usize,
    /// Objects whose module anchors could not be generated.
    pub build_failures: usize,
}

/// Deterministic material summary for a native scene.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SceneMaterialSummary {
    /// Kit material identifier.
    pub id: String,
    /// Optional procedural texture kind identifier.
    pub texture: Option<String>,
    /// Procedural texture size in pixels.
    pub texture_size: u32,
    /// Deterministic texture seed.
    pub texture_seed: u64,
}

/// Complete deterministic summary of a native scene.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneInspection {
    /// Scene name.
    pub name: String,
    /// Scene generation seed.
    pub seed: u64,
    /// Object count.
    pub objects: usize,
    /// Object counts per scene layer in lexicographic layer order.
    pub layers: BTreeMap<String, usize>,
    /// Collider breakdown.
    pub colliders: SceneColliderSummary,
    /// Identifiers of objects placed on the trigger layer.
    pub triggers: Vec<String>,
    /// Derived module anchor breakdown.
    pub anchors: SceneAnchorSummary,
    /// Declared materials in declaration order.
    pub materials: Vec<SceneMaterialSummary>,
    /// Explicit light count.
    pub lights: usize,
    /// Explicit particle emitter count.
    pub particles: usize,
    /// Water basin count.
    pub waters: usize,
    /// Dynamic module count.
    pub dynamics: usize,
    /// Whether terrain is declared.
    pub has_terrain: bool,
    /// Whether sky is declared.
    pub has_sky: bool,
    /// Whether lighting is declared.
    pub has_lighting: bool,
}

/// Deterministic inspection report for a native asset or scene.
#[derive(Clone, Debug, PartialEq)]
pub struct InspectReport {
    /// Report schema version ([`INSPECT_VERSION`]).
    pub version: u32,
    /// `true` when no error diagnostics were found.
    pub ok: bool,
    /// Kind of the inspected document.
    pub kind: AssetKind,
    /// Input file name as passed by the caller.
    pub file: String,
    /// Expected schema tag.
    pub schema: String,
    /// Expected schema version.
    pub schema_version: u64,
    /// Deterministic counters including diagnostics.
    pub counts: Counts,
    /// Native asset summary when parsing succeeded.
    pub native: Option<NativeInspection>,
    /// Native scene summary when parsing succeeded.
    pub scene: Option<SceneInspection>,
    /// Error diagnostics sorted by `(path, code, message)`.
    pub errors: Vec<Diagnostic>,
    /// Warning diagnostics sorted by `(path, code, message)`.
    pub warnings: Vec<Diagnostic>,
}

impl InspectReport {
    fn from_report(
        report: Report,
        native: Option<NativeInspection>,
        scene: Option<SceneInspection>,
    ) -> Self {
        let (schema, schema_version) = match report.kind {
            AssetKind::Native => (NATIVE_SCHEMA.to_owned(), u64::from(NATIVE_ASSET_VERSION)),
            AssetKind::Scene => (SCENE_FORMAT.to_owned(), SCENE_VERSION),
        };
        Self {
            version: INSPECT_VERSION,
            ok: report.ok,
            kind: report.kind,
            file: report.file,
            schema,
            schema_version,
            counts: report.counts,
            native,
            scene,
            errors: report.errors,
            warnings: report.warnings,
        }
    }

    /// Serialize the inspection report into a strict [`json::Value`] tree.
    pub fn to_json_value(&self) -> Result<Json, JsonError> {
        let mut object = Json::object();
        object.insert("version", Json::number(f64::from(self.version))?)?;
        object.insert("ok", Json::Bool(self.ok))?;
        object.insert("kind", Json::string(self.kind.as_str()))?;
        object.insert("file", Json::string(&self.file))?;
        object.insert("schema", Json::string(&self.schema))?;
        object.insert("schema_version", json_u64(self.schema_version)?)?;
        let details = match (&self.native, &self.scene) {
            (Some(native), _) => native_inspection_to_json(native)?,
            (_, Some(scene)) => scene_inspection_to_json(scene)?,
            _ => Json::Null,
        };
        object.insert("details", details)?;
        let mut counts = Json::object();
        for (name, value) in self.counts.iter() {
            counts.insert(name, json_usize(value)?)?;
        }
        object.insert("counts", counts)?;
        let errors = self
            .errors
            .iter()
            .map(diagnostic_to_json)
            .collect::<Result<Vec<_>, _>>()?;
        object.insert("errors", Json::Array(errors))?;
        let warnings = self
            .warnings
            .iter()
            .map(diagnostic_to_json)
            .collect::<Result<Vec<_>, _>>()?;
        object.insert("warnings", Json::Array(warnings))?;
        Ok(object)
    }

    /// Serialize the inspection report as compact strict JSON text.
    pub fn to_json_string(&self) -> Result<String, JsonError> {
        json::to_string(&self.to_json_value()?)
    }

    /// Format the inspection report as deterministic Russian text for stdout.
    #[must_use]
    pub fn human_summary(&self) -> String {
        let mut output = String::new();
        let status = if self.ok {
            "проверка пройдена"
        } else {
            "проверка не пройдена"
        };
        let _ = writeln!(
            output,
            "{} {}: {status} (ошибок — {}, предупреждений — {})",
            self.kind.label_ru(),
            self.file,
            self.errors.len(),
            self.warnings.len()
        );
        let _ = writeln!(output, "  схема: {} v{}", self.schema, self.schema_version);
        if let Some(native) = &self.native {
            write_native_human(&mut output, native);
        }
        if let Some(scene) = &self.scene {
            write_scene_human(&mut output, scene);
        }
        append_diagnostics(&mut output, &self.errors, &self.warnings);
        output.truncate(output.trim_end().len());
        output
    }
}

fn json_u64(value: u64) -> Result<Json, JsonError> {
    Json::number(value as f64)
}

fn json_usize(value: usize) -> Result<Json, JsonError> {
    Json::number(value as f64)
}

fn append_diagnostics(output: &mut String, errors: &[Diagnostic], warnings: &[Diagnostic]) {
    for diagnostic in errors {
        let _ = writeln!(
            output,
            "  ошибка [{}] {}: {}",
            diagnostic.code, diagnostic.path, diagnostic.message
        );
    }
    for diagnostic in warnings {
        let _ = writeln!(
            output,
            "  предупреждение [{}] {}: {}",
            diagnostic.code, diagnostic.path, diagnostic.message
        );
    }
}

fn write_native_human(output: &mut String, native: &NativeInspection) {
    let _ = writeln!(output, "  ассет: {} — {}", native.id, native.name);
    let _ = writeln!(
        output,
        "  меши: {}; вершин: {}; UV: {}; нормалей: {}; индексов: {}; треугольников: {}; подмешей: {}",
        usize::from(native.mesh.present),
        native.mesh.vertices,
        native.mesh.uvs,
        native.mesh.normals,
        native.mesh.indices,
        native.mesh.triangles,
        native.mesh.submeshes
    );
    let _ = writeln!(
        output,
        "  скелет: {}; суставов: {} (деформирующих: {}, сокетов: {}, с лимитами: {})",
        if native.skeleton.present {
            "есть"
        } else {
            "нет"
        },
        native.skeleton.joints,
        native.skeleton.deform_joints,
        native.skeleton.socket_joints,
        native.skeleton.limits_enabled
    );
    let _ = writeln!(
        output,
        "  skin: {}; режим: {}; весов: {}; влияний: {}; макс. влияний на вершину: {}",
        if native.skin.present {
            "есть"
        } else {
            "нет"
        },
        native.skin.mode.as_deref().map_or("нет", |mode| mode),
        native.skin.weights,
        native.skin.total_influences,
        native.skin.max_influences
    );
    let _ = writeln!(
        output,
        "  анимации: {}; дорожек: {}; ключей: {}; событий: {}; макс. длительность: {:.3} с",
        native.animations.len(),
        native.total_tracks,
        native.total_keys,
        native.total_events,
        native.max_duration
    );
    for clip in &native.animations {
        let _ = writeln!(
            output,
            "    клип {} ({}): цикл {}, длительность {:.3} с, дорожек {}, ключей {}, событий {}",
            clip.id, clip.name, clip.loop_mode, clip.duration, clip.tracks, clip.keys, clip.events
        );
    }
    let _ = writeln!(output, "  материалы: {}", native.materials.len());
    for material in &native.materials {
        let _ = writeln!(
            output,
            "    материал {} ({}): шейдер {}, параметров {}, текстур {}",
            material.id,
            material.name,
            material.shader.as_deref().map_or("нет", |shader| shader),
            material.parameters,
            material.textures
        );
    }
}

fn write_scene_human(output: &mut String, scene: &SceneInspection) {
    let _ = writeln!(output, "  сцена: {} (seed {})", scene.name, scene.seed);
    let mut layers = String::new();
    for (layer, count) in &scene.layers {
        if !layers.is_empty() {
            layers.push_str(", ");
        }
        let _ = write!(layers, "{layer}={count}");
    }
    let _ = writeln!(output, "  объекты: {}; слои: {layers}", scene.objects);
    let _ = writeln!(
        output,
        "  коллайдеры: {} (коробки — {}, сферы — {})",
        scene.colliders.total, scene.colliders.boxes, scene.colliders.spheres
    );
    let triggers = if scene.triggers.is_empty() {
        "нет".to_owned()
    } else {
        scene.triggers.join(", ")
    };
    let _ = writeln!(output, "  триггеры: {} [{triggers}]", scene.triggers.len());
    let _ = writeln!(
        output,
        "  якоря: {} (свет — {}, частицы — {}, взаимодействие — {}, сокеты — {}; ошибок сборки — {})",
        scene.anchors.total,
        scene.anchors.light,
        scene.anchors.particles,
        scene.anchors.interaction,
        scene.anchors.socket,
        scene.anchors.build_failures
    );
    let _ = writeln!(output, "  материалы: {}", scene.materials.len());
    for material in &scene.materials {
        let _ = writeln!(
            output,
            "    материал {}: текстура {}, размер {}, seed {}",
            material.id,
            material.texture.as_deref().map_or("нет", |texture| texture),
            material.texture_size,
            material.texture_seed
        );
    }
    let _ = writeln!(
        output,
        "  свет: {}; частицы: {}; воды: {}; динамика: {}; рельеф: {}; небо: {}; освещение: {}",
        scene.lights,
        scene.particles,
        scene.waters,
        scene.dynamics,
        if scene.has_terrain { "да" } else { "нет" },
        if scene.has_sky { "да" } else { "нет" },
        if scene.has_lighting { "да" } else { "нет" }
    );
}

fn native_inspection_to_json(native: &NativeInspection) -> Result<Json, JsonError> {
    let mut object = Json::object();
    object.insert("id", Json::string(&native.id))?;
    object.insert("name", Json::string(&native.name))?;
    let mut mesh = Json::object();
    mesh.insert("present", Json::Bool(native.mesh.present))?;
    mesh.insert("vertices", json_usize(native.mesh.vertices)?)?;
    mesh.insert("uvs", json_usize(native.mesh.uvs)?)?;
    mesh.insert("has_normals", Json::Bool(native.mesh.has_normals))?;
    mesh.insert("normals", json_usize(native.mesh.normals)?)?;
    mesh.insert("indices", json_usize(native.mesh.indices)?)?;
    mesh.insert("triangles", json_usize(native.mesh.triangles)?)?;
    mesh.insert("submeshes", json_usize(native.mesh.submeshes)?)?;
    object.insert("mesh", mesh)?;
    let mut skeleton = Json::object();
    skeleton.insert("present", Json::Bool(native.skeleton.present))?;
    skeleton.insert("joints", json_usize(native.skeleton.joints)?)?;
    skeleton.insert("deform_joints", json_usize(native.skeleton.deform_joints)?)?;
    skeleton.insert("socket_joints", json_usize(native.skeleton.socket_joints)?)?;
    skeleton.insert(
        "limits_enabled",
        json_usize(native.skeleton.limits_enabled)?,
    )?;
    object.insert("skeleton", skeleton)?;
    let mut skin = Json::object();
    skin.insert("present", Json::Bool(native.skin.present))?;
    skin.insert(
        "mode",
        native.skin.mode.as_deref().map_or(Json::Null, Json::string),
    )?;
    skin.insert("weights", json_usize(native.skin.weights)?)?;
    skin.insert(
        "total_influences",
        json_usize(native.skin.total_influences)?,
    )?;
    skin.insert("max_influences", json_usize(native.skin.max_influences)?)?;
    object.insert("skin", skin)?;
    let materials = native
        .materials
        .iter()
        .map(native_material_to_json)
        .collect::<Result<Vec<_>, _>>()?;
    object.insert("materials", Json::Array(materials))?;
    let mut animations = Json::object();
    animations.insert("count", json_usize(native.animations.len())?)?;
    animations.insert("tracks", json_usize(native.total_tracks)?)?;
    animations.insert("keys", json_usize(native.total_keys)?)?;
    animations.insert("events", json_usize(native.total_events)?)?;
    animations.insert("max_duration", Json::number(native.max_duration)?)?;
    let clips = native
        .animations
        .iter()
        .map(native_animation_to_json)
        .collect::<Result<Vec<_>, _>>()?;
    animations.insert("clips", Json::Array(clips))?;
    object.insert("animations", animations)?;
    object.insert("limits", native_limits_to_json()?)?;
    Ok(object)
}

fn native_material_to_json(material: &NativeMaterialSummary) -> Result<Json, JsonError> {
    let mut object = Json::object();
    object.insert("id", Json::string(&material.id))?;
    object.insert("name", Json::string(&material.name))?;
    object.insert(
        "shader",
        material.shader.as_deref().map_or(Json::Null, Json::string),
    )?;
    object.insert("parameters", json_usize(material.parameters)?)?;
    object.insert("textures", json_usize(material.textures)?)?;
    Ok(object)
}

fn native_animation_to_json(clip: &NativeAnimationSummary) -> Result<Json, JsonError> {
    let mut object = Json::object();
    object.insert("id", Json::string(&clip.id))?;
    object.insert("name", Json::string(&clip.name))?;
    object.insert("loop", Json::string(&clip.loop_mode))?;
    object.insert("duration", Json::number(clip.duration)?)?;
    object.insert("tracks", json_usize(clip.tracks)?)?;
    object.insert("keys", json_usize(clip.keys)?)?;
    object.insert("events", json_usize(clip.events)?)?;
    Ok(object)
}

fn native_limits_to_json() -> Result<Json, JsonError> {
    let mut object = Json::object();
    object.insert("max_vertices", json_usize(MAX_NATIVE_VERTICES)?)?;
    object.insert("max_indices", json_usize(MAX_NATIVE_INDICES)?)?;
    object.insert("max_joints", json_usize(MAX_NATIVE_JOINTS)?)?;
    object.insert("max_materials", json_usize(MAX_NATIVE_MATERIALS)?)?;
    object.insert("max_submeshes", json_usize(MAX_NATIVE_SUBMESHES)?)?;
    object.insert("max_metadata", json_usize(MAX_NATIVE_METADATA_ENTRIES)?)?;
    object.insert("max_animations", json_usize(MAX_NATIVE_ANIMATIONS)?)?;
    object.insert("max_tracks", json_usize(MAX_NATIVE_TRACKS)?)?;
    object.insert("max_keys_per_track", json_usize(MAX_NATIVE_KEYS_PER_TRACK)?)?;
    object.insert("max_events", json_usize(MAX_NATIVE_EVENTS)?)?;
    object.insert(
        "max_material_parameters",
        json_usize(MAX_NATIVE_MATERIAL_PARAMETERS)?,
    )?;
    object.insert(
        "max_material_textures",
        json_usize(MAX_NATIVE_MATERIAL_TEXTURES)?,
    )?;
    Ok(object)
}

fn scene_inspection_to_json(scene: &SceneInspection) -> Result<Json, JsonError> {
    let mut object = Json::object();
    object.insert("name", Json::string(&scene.name))?;
    object.insert("seed", json_u64(scene.seed)?)?;
    object.insert("objects", json_usize(scene.objects)?)?;
    let mut layers = Json::object();
    for (layer, count) in &scene.layers {
        layers.insert(layer.clone(), json_usize(*count)?)?;
    }
    object.insert("layers", layers)?;
    let mut colliders = Json::object();
    colliders.insert("total", json_usize(scene.colliders.total)?)?;
    colliders.insert("boxes", json_usize(scene.colliders.boxes)?)?;
    colliders.insert("spheres", json_usize(scene.colliders.spheres)?)?;
    object.insert("colliders", colliders)?;
    let triggers = scene.triggers.iter().map(Json::string).collect::<Vec<_>>();
    object.insert("triggers", Json::Array(triggers))?;
    let mut anchors = Json::object();
    anchors.insert("total", json_usize(scene.anchors.total)?)?;
    anchors.insert("light", json_usize(scene.anchors.light)?)?;
    anchors.insert("particles", json_usize(scene.anchors.particles)?)?;
    anchors.insert("interaction", json_usize(scene.anchors.interaction)?)?;
    anchors.insert("socket", json_usize(scene.anchors.socket)?)?;
    anchors.insert("build_failures", json_usize(scene.anchors.build_failures)?)?;
    object.insert("anchors", anchors)?;
    let materials = scene
        .materials
        .iter()
        .map(scene_material_to_json)
        .collect::<Result<Vec<_>, _>>()?;
    object.insert("materials", Json::Array(materials))?;
    object.insert("lights", json_usize(scene.lights)?)?;
    object.insert("particles", json_usize(scene.particles)?)?;
    object.insert("waters", json_usize(scene.waters)?)?;
    object.insert("dynamics", json_usize(scene.dynamics)?)?;
    object.insert("has_terrain", Json::Bool(scene.has_terrain))?;
    object.insert("has_sky", Json::Bool(scene.has_sky))?;
    object.insert("has_lighting", Json::Bool(scene.has_lighting))?;
    object.insert("limits", scene_limits_to_json()?)?;
    Ok(object)
}

fn scene_material_to_json(material: &SceneMaterialSummary) -> Result<Json, JsonError> {
    let mut object = Json::object();
    object.insert("id", Json::string(&material.id))?;
    object.insert(
        "texture",
        material.texture.as_deref().map_or(Json::Null, Json::string),
    )?;
    object.insert("texture_size", json_u64(u64::from(material.texture_size))?)?;
    object.insert("texture_seed", json_u64(material.texture_seed)?)?;
    Ok(object)
}

fn scene_limits_to_json() -> Result<Json, JsonError> {
    let mut object = Json::object();
    object.insert("max_objects", json_usize(MAX_KIT_OBJECTS)?)?;
    object.insert("max_materials", json_usize(MAX_SCENE_MATERIALS)?)?;
    object.insert("max_lights", json_usize(MAX_SCENE_LIGHTS)?)?;
    object.insert("max_particles", json_usize(MAX_SCENE_PARTICLES)?)?;
    object.insert("max_waters", json_usize(MAX_SCENE_WATERS)?)?;
    object.insert("max_dynamics", json_usize(MAX_SCENE_DYNAMICS)?)?;
    Ok(object)
}

fn loop_mode_name(loop_mode: LoopMode) -> &'static str {
    match loop_mode {
        LoopMode::Clamp => "clamp",
        LoopMode::Loop => "loop",
        LoopMode::PingPong => "ping_pong",
    }
}

fn summarize_native_mesh(mesh: Option<&super::native_asset::NativeMesh>) -> NativeMeshSummary {
    match mesh {
        Some(mesh) => NativeMeshSummary {
            present: true,
            vertices: mesh.vertices.len(),
            uvs: mesh.uvs.len(),
            has_normals: mesh.normals.is_some(),
            normals: mesh.normals.as_ref().map_or(0, Vec::len),
            indices: mesh.indices.len(),
            triangles: mesh.indices.len() / 3,
            submeshes: mesh.submeshes.len(),
        },
        None => NativeMeshSummary {
            present: false,
            vertices: 0,
            uvs: 0,
            has_normals: false,
            normals: 0,
            indices: 0,
            triangles: 0,
            submeshes: 0,
        },
    }
}

fn summarize_native_skeleton(
    skeleton: Option<&super::native_asset::NativeSkeleton>,
) -> NativeSkeletonSummary {
    match skeleton {
        Some(skeleton) => {
            let deform_joints = skeleton.joints.iter().filter(|joint| joint.deform).count();
            let socket_joints = skeleton.joints.iter().filter(|joint| joint.socket).count();
            let limits_enabled = skeleton
                .joints
                .iter()
                .filter(|joint| joint.limits.enabled)
                .count();
            NativeSkeletonSummary {
                present: true,
                joints: skeleton.joints.len(),
                deform_joints,
                socket_joints,
                limits_enabled,
            }
        }
        None => NativeSkeletonSummary {
            present: false,
            joints: 0,
            deform_joints: 0,
            socket_joints: 0,
            limits_enabled: 0,
        },
    }
}

fn summarize_native_skin(skin: Option<&super::native_asset::NativeSkin>) -> NativeSkinSummary {
    match skin {
        Some(skin) => {
            let mut total_influences = 0_usize;
            let mut max_influences = 0_usize;
            for weights in &skin.weights {
                let active = weights.weights.iter().filter(|value| **value > 0.0).count();
                total_influences = total_influences.saturating_add(active);
                max_influences = max_influences.max(active);
            }
            NativeSkinSummary {
                present: true,
                mode: Some(skin.mode.as_str().to_owned()),
                weights: skin.weights.len(),
                total_influences,
                max_influences,
            }
        }
        None => NativeSkinSummary {
            present: false,
            mode: None,
            weights: 0,
            total_influences: 0,
            max_influences: 0,
        },
    }
}

fn summarize_native_materials(
    materials: &[super::native_asset::NativeMaterial],
) -> Vec<NativeMaterialSummary> {
    materials
        .iter()
        .map(|material| NativeMaterialSummary {
            id: material.id.clone(),
            name: material.name.clone(),
            shader: material.shader.clone(),
            parameters: material.parameters.len(),
            textures: material.textures.len(),
        })
        .collect()
}

struct NativeAnimationTotals {
    animations: Vec<NativeAnimationSummary>,
    total_tracks: usize,
    total_keys: usize,
    total_events: usize,
    max_duration: f64,
}

fn summarize_native_animations(
    animations_in: &[super::native_asset::NativeAnimation],
) -> NativeAnimationTotals {
    let mut animations = Vec::with_capacity(animations_in.len());
    let mut total_tracks = 0_usize;
    let mut total_keys = 0_usize;
    let mut total_events = 0_usize;
    let mut max_duration = 0.0_f64;
    for animation in animations_in {
        let tracks = animation.clip.tracks();
        let keys = tracks
            .iter()
            .map(super::animation::Track::key_count)
            .fold(0_usize, usize::saturating_add);
        let duration = animation.clip.duration();
        total_tracks = total_tracks.saturating_add(tracks.len());
        total_keys = total_keys.saturating_add(keys);
        total_events = total_events.saturating_add(animation.clip.events().len());
        if duration.is_finite() && duration > max_duration {
            max_duration = duration;
        }
        animations.push(NativeAnimationSummary {
            id: animation.id.clone(),
            name: animation.clip.name().to_owned(),
            loop_mode: loop_mode_name(animation.loop_mode).to_owned(),
            duration,
            tracks: tracks.len(),
            keys,
            events: animation.clip.events().len(),
        });
    }
    NativeAnimationTotals {
        animations,
        total_tracks,
        total_keys,
        total_events,
        max_duration,
    }
}

fn summarize_native_asset(asset: &NativeAsset) -> NativeInspection {
    let mesh = summarize_native_mesh(asset.mesh.as_ref());
    let skeleton = summarize_native_skeleton(asset.skeleton.as_ref());
    let skin = summarize_native_skin(asset.skin.as_ref());
    let materials = summarize_native_materials(&asset.materials);
    let animation_totals = summarize_native_animations(&asset.animations);
    NativeInspection {
        id: asset.id.clone(),
        name: asset.name.clone(),
        mesh,
        skeleton,
        skin,
        materials,
        animations: animation_totals.animations,
        total_tracks: animation_totals.total_tracks,
        total_keys: animation_totals.total_keys,
        total_events: animation_totals.total_events,
        max_duration: animation_totals.max_duration,
    }
}

fn record_native_counts(findings: &mut Findings, summary: &NativeInspection) {
    findings
        .counts
        .insert("meshes", usize::from(summary.mesh.present));
    findings.counts.insert("vertices", summary.mesh.vertices);
    findings.counts.insert("uvs", summary.mesh.uvs);
    findings.counts.insert("normals", summary.mesh.normals);
    findings.counts.insert("indices", summary.mesh.indices);
    findings.counts.insert("triangles", summary.mesh.triangles);
    findings.counts.insert("submeshes", summary.mesh.submeshes);
    findings.counts.insert("joints", summary.skeleton.joints);
    findings
        .counts
        .insert("deform_joints", summary.skeleton.deform_joints);
    findings
        .counts
        .insert("socket_joints", summary.skeleton.socket_joints);
    findings
        .counts
        .insert("limits_enabled", summary.skeleton.limits_enabled);
    findings.counts.insert("skin_weights", summary.skin.weights);
    findings
        .counts
        .insert("skin_influences", summary.skin.total_influences);
    findings
        .counts
        .insert("max_influences", summary.skin.max_influences);
    findings.counts.insert("materials", summary.materials.len());
    findings
        .counts
        .insert("animations", summary.animations.len());
    findings.counts.insert("tracks", summary.total_tracks);
    findings.counts.insert("keys", summary.total_keys);
    findings.counts.insert("events", summary.total_events);
}

fn summarize_scene(findings: &mut Findings, scene: &NativeScene) -> SceneInspection {
    let mut layers: BTreeMap<String, usize> = BTreeMap::new();
    for layer in SceneLayer::ALL {
        layers.insert(layer.id().to_owned(), 0);
    }
    let mut colliders = SceneColliderSummary::default();
    let mut triggers = Vec::new();
    let mut anchors = SceneAnchorSummary::default();
    for (index, object) in scene.objects.iter().enumerate() {
        if let Some(count) = layers.get_mut(object.layer.id()) {
            *count = count.saturating_add(1);
        }
        if let Some(collider) = &object.collider {
            colliders.total = colliders.total.saturating_add(1);
            match collider {
                KitCollider::Box { .. } => {
                    colliders.boxes = colliders.boxes.saturating_add(1);
                }
                KitCollider::Sphere { .. } => {
                    colliders.spheres = colliders.spheres.saturating_add(1);
                }
            }
        }
        if object.layer == SceneLayer::Triggers {
            triggers.push(object.id.clone());
        }
        match build_module(object.module, &object.params) {
            Ok(module) => {
                for anchor in &module.anchors {
                    anchors.total = anchors.total.saturating_add(1);
                    match anchor.kind {
                        KitAnchorKind::Light => {
                            anchors.light = anchors.light.saturating_add(1);
                        }
                        KitAnchorKind::Particles => {
                            anchors.particles = anchors.particles.saturating_add(1);
                        }
                        KitAnchorKind::Interaction => {
                            anchors.interaction = anchors.interaction.saturating_add(1);
                        }
                        KitAnchorKind::Socket => {
                            anchors.socket = anchors.socket.saturating_add(1);
                        }
                    }
                }
            }
            Err(error) => {
                anchors.build_failures = anchors.build_failures.saturating_add(1);
                findings.warning(
                    "anchor-summary-unavailable",
                    format!("objects[{index}]"),
                    format!(
                        "не удалось построить якоря модуля объекта '{}': {error}",
                        object.id
                    ),
                );
            }
        }
    }
    let materials = scene
        .materials
        .iter()
        .map(|material| SceneMaterialSummary {
            id: material.id.id().to_owned(),
            texture: material.texture.map(|kind| kind.id().to_owned()),
            texture_size: material.texture_size,
            texture_seed: material.texture_seed,
        })
        .collect();
    SceneInspection {
        name: scene.name.clone(),
        seed: scene.seed,
        objects: scene.objects.len(),
        layers,
        colliders,
        triggers,
        anchors,
        materials,
        lights: scene.lights.len(),
        particles: scene.particles.len(),
        waters: scene.waters.len(),
        dynamics: scene.dynamics.len(),
        has_terrain: scene.terrain.is_some(),
        has_sky: scene.sky.is_some(),
        has_lighting: scene.lighting.is_some(),
    }
}

fn record_scene_counts(findings: &mut Findings, summary: &SceneInspection) {
    findings.counts.insert("objects", summary.objects);
    findings.counts.insert("materials", summary.materials.len());
    findings.counts.insert("lights", summary.lights);
    findings.counts.insert("particles", summary.particles);
    findings.counts.insert("waters", summary.waters);
    findings.counts.insert("dynamics", summary.dynamics);
    findings.counts.insert("colliders", summary.colliders.total);
    findings
        .counts
        .insert("collider_boxes", summary.colliders.boxes);
    findings
        .counts
        .insert("collider_spheres", summary.colliders.spheres);
    findings.counts.insert("triggers", summary.triggers.len());
    findings.counts.insert("anchors", summary.anchors.total);
    findings
        .counts
        .insert("anchor_build_failures", summary.anchors.build_failures);
}

/// Inspect a native scene from UTF-8 text without touching the file system.
#[must_use]
pub fn inspect_scene_text(file: &str, text: &str) -> InspectReport {
    inspect_text_with_limit(AssetKind::Scene, file, text, MAX_LINT_FILE_BYTES)
}

/// Inspect a native asset from UTF-8 text without touching the file system.
#[must_use]
pub fn inspect_native_text(file: &str, text: &str) -> InspectReport {
    inspect_text_with_limit(AssetKind::Native, file, text, MAX_LINT_FILE_BYTES)
}

/// Read and inspect a native scene file. The file is never modified.
pub fn inspect_scene_file(path: &Path) -> Result<InspectReport, InspectError> {
    inspect_file(path, AssetKind::Scene)
}

/// Read and inspect a native asset file. The file is never modified.
pub fn inspect_native_file(path: &Path) -> Result<InspectReport, InspectError> {
    inspect_file(path, AssetKind::Native)
}

/// Read and inspect a document of the given kind from disk.
///
/// Only I/O and UTF-8 failures return [`InspectError`]. A file larger than
/// [`MAX_LINT_FILE_BYTES`] yields an `ok == false` report with the
/// `file-too-large` diagnostic and no details.
pub fn inspect_file(path: &Path, kind: AssetKind) -> Result<InspectReport, InspectError> {
    let file = path.to_string_lossy().into_owned();
    match read_limited(path, MAX_LINT_FILE_BYTES)? {
        LimitedRead::Data(data) => {
            let text = String::from_utf8(data).map_err(|_| InspectError::Io {
                path: file.clone(),
                message: "файл не является корректным UTF-8".into(),
            })?;
            Ok(inspect_text_with_limit(
                kind,
                &file,
                &text,
                MAX_LINT_FILE_BYTES,
            ))
        }
        LimitedRead::TooLarge { actual_bytes } => {
            let report = too_large_report(kind, file, actual_bytes, MAX_LINT_FILE_BYTES);
            Ok(InspectReport::from_report(report, None, None))
        }
    }
}

fn inspect_text_with_limit(
    kind: AssetKind,
    file: &str,
    text: &str,
    max_bytes: usize,
) -> InspectReport {
    if text.len() > max_bytes {
        let report = too_large_report(kind, file.to_owned(), Some(text.len() as u64), max_bytes);
        return InspectReport::from_report(report, None, None);
    }
    let mut findings = Findings::default();
    let mut native = None;
    let mut scene = None;
    match kind {
        AssetKind::Native => match NativeAsset::from_json_str(text) {
            Ok(asset) => {
                lint_native_struct(&mut findings, &asset);
                let summary = summarize_native_asset(&asset);
                record_native_counts(&mut findings, &summary);
                native = Some(summary);
            }
            Err(error) => {
                let (code, path) = native_error_code(&error);
                findings.error(code, path, error.to_string());
            }
        },
        AssetKind::Scene => match json::parse(text) {
            Err(error) => {
                if error == JsonError::NonFinite {
                    findings.error(
                        "non-finite",
                        "$",
                        "числовое значение NaN/Inf недопустимо в JSON сцены",
                    );
                } else {
                    findings.error("json-syntax", "$", format!("ошибка JSON сцены: {error}"));
                }
            }
            Ok(value) => match NativeScene::from_json_value(&value) {
                Ok(scene_value) => {
                    lint_scene_struct(&mut findings, &scene_value);
                    let summary = summarize_scene(&mut findings, &scene_value);
                    record_scene_counts(&mut findings, &summary);
                    scene = Some(summary);
                }
                Err(error) => {
                    let (code, path) = scene_error_code(&error);
                    findings.error(code, path, error.to_string());
                }
            },
        },
    }
    let report = findings.finish(kind, file.to_owned());
    InspectReport::from_report(report, native, scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::MeshAsset;
    use crate::json::Value as Json;
    use crate::native_asset::{NativeMaterial, NativeMesh, NativeSubmesh};

    const REAL_SCENE: &str =
        include_str!("../../examples/editor/locations/dvor_u_prohoda.native.json");

    fn valid_asset() -> NativeAsset {
        let mesh = MeshAsset::from_obj(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        NativeAsset::from_mesh(&mesh, "demo", "Demo").unwrap()
    }

    fn material(id: &str, name: &str) -> NativeMaterial {
        NativeMaterial {
            id: id.to_owned(),
            name: name.to_owned(),
            shader: None,
            parameters: BTreeMap::new(),
            textures: BTreeMap::new(),
        }
    }

    #[test]
    fn real_scene_example_lints_successfully_and_deterministically() {
        let first = lint_scene_text("dvor_u_prohoda.native.json", REAL_SCENE);
        assert!(first.ok, "errors: {:?}", first.errors);
        assert!(first.errors.is_empty());
        assert_eq!(first.version, REPORT_VERSION);
        assert_eq!(first.kind, AssetKind::Scene);
        assert_eq!(first.counts.get("objects"), Some(102));
        assert_eq!(first.counts.get("materials"), Some(33));
        assert_eq!(first.counts.get("particles"), Some(8));
        assert_eq!(first.counts.get("dynamics"), Some(10));
        assert_eq!(first.counts.get("errors"), Some(0));

        let second = lint_scene_text("dvor_u_prohoda.native.json", REAL_SCENE);
        assert_eq!(first, second);
        assert_eq!(
            first.to_json_string().unwrap(),
            second.to_json_string().unwrap()
        );
        let summary = first.human_summary();
        assert!(summary.contains("проверка пройдена"));
        assert!(summary.contains("сцена"));
    }

    #[test]
    fn scene_reports_syntax_unknown_field_non_finite_and_schema_errors() {
        let broken = lint_scene_text("broken.json", "{ \"format\": ");
        assert!(!broken.ok);
        assert_eq!(broken.errors.len(), 1);
        assert_eq!(broken.errors[0].code, "json-syntax");
        assert_eq!(broken.errors[0].path, "$");

        let unknown_text = REAL_SCENE.replacen(
            "\"format\": \"3tone.native_scene\",",
            "\"format\": \"3tone.native_scene\",\n    \"extra\": 1,",
            1,
        );
        assert_ne!(unknown_text, REAL_SCENE);
        let unknown = lint_scene_text("unknown.json", &unknown_text);
        assert!(!unknown.ok);
        assert_eq!(unknown.errors[0].code, "unknown-field");
        assert_eq!(unknown.errors[0].path, "scene.extra");

        let non_finite_text = REAL_SCENE.replacen("\"seed\": 20261230", "\"seed\": 1e999", 1);
        assert_ne!(non_finite_text, REAL_SCENE);
        let non_finite = lint_scene_text("inf.json", &non_finite_text);
        assert!(!non_finite.ok);
        assert_eq!(non_finite.errors[0].code, "non-finite");

        let wrong_version = REAL_SCENE.replacen("\"version\": 1,", "\"version\": 2,", 1);
        let version = lint_scene_text("v2.json", &wrong_version);
        assert!(!version.ok);
        assert_eq!(version.errors[0].code, "unsupported-version");

        let empty = lint_scene_text("empty.json", "");
        assert!(!empty.ok);
        assert_eq!(empty.errors[0].code, "json-syntax");
    }

    #[test]
    fn scene_flags_undeclared_material_and_cross_namespace_duplicate_id() {
        let mut value = json::parse(REAL_SCENE).unwrap();
        let Json::Object(entries) = &mut value else {
            panic!("scene fixture must be a JSON object");
        };
        for (key, item) in entries.iter_mut() {
            if key == "materials" {
                if let Json::Array(materials) = item {
                    materials.retain(|material| {
                        material.get("id").and_then(Json::as_str) != Some("brick")
                    });
                }
            }
            if key == "objects" {
                if let Json::Array(objects) = item {
                    if let Some(Json::Object(object)) = objects.first_mut() {
                        for (field, field_value) in object.iter_mut() {
                            if field == "material" {
                                *field_value = Json::string("brick");
                            }
                        }
                    }
                }
            }
            if key == "particles" {
                if let Json::Array(particles) = item {
                    if let Some(Json::Object(particle)) = particles.first_mut() {
                        for (field, field_value) in particle.iter_mut() {
                            if field == "id" {
                                *field_value = Json::string("paving_0_0");
                            }
                        }
                    }
                }
            }
        }
        let text = json::to_string_pretty(&value).unwrap();
        let report = lint_scene_text("mutated.json", &text);
        assert!(!report.ok);
        assert!(report
            .errors
            .iter()
            .any(|d| d.code == "undeclared-material" && d.path == "objects[0].material"));
        assert!(report
            .warnings
            .iter()
            .any(|d| d.code == "duplicate-id" && d.path == "particles[0].id"));
    }

    #[test]
    fn native_asset_success_json_report_and_human_summary() {
        let json = valid_asset().to_json_str().unwrap();
        let report = lint_native_text("mesh.native.json", &json);
        assert!(report.ok, "errors: {:?}", report.errors);
        assert_eq!(report.kind, AssetKind::Native);
        assert_eq!(report.counts.get("vertices"), Some(3));
        assert_eq!(report.counts.get("indices"), Some(3));
        assert_eq!(report.counts.get("errors"), Some(0));

        let json_text = report.to_json_string().unwrap();
        let parsed = json::parse(&json_text).unwrap();
        assert_eq!(parsed.get("version").and_then(Json::as_u64), Some(1));
        assert_eq!(parsed.get("ok"), Some(&Json::Bool(true)));
        assert_eq!(parsed.get("kind").and_then(Json::as_str), Some("native"));
        assert_eq!(
            parsed.get("file").and_then(Json::as_str),
            Some("mesh.native.json")
        );
        assert_eq!(
            parsed
                .get("counts")
                .and_then(|counts| counts.get("vertices"))
                .and_then(Json::as_u64),
            Some(3)
        );
        assert_eq!(
            parsed
                .get("errors")
                .and_then(Json::as_array)
                .map(<[Json]>::len),
            Some(0)
        );
        assert_eq!(
            parsed
                .get("warnings")
                .and_then(Json::as_array)
                .map(<[Json]>::len),
            Some(0)
        );
        assert_eq!(report.to_json_string().unwrap(), json_text);
        assert!(report.human_summary().contains("native-ассет"));
    }

    #[test]
    fn native_asset_reports_syntax_unknown_field_and_non_finite() {
        let broken = lint_native_text("broken.json", "{");
        assert!(!broken.ok);
        assert_eq!(broken.errors[0].code, "json-syntax");

        let json = valid_asset().to_json_str().unwrap();
        let unknown_text = json.replacen(
            "\"schema_version\": 1,",
            "\"schema_version\": 1,\n  \"extra\": true,",
            1,
        );
        assert_ne!(unknown_text, json);
        let unknown = lint_native_text("unknown.json", &unknown_text);
        assert!(!unknown.ok);
        assert_eq!(unknown.errors[0].code, "unknown-field");
        assert_eq!(unknown.errors[0].path, "asset.extra");

        let inf_text = json.replacen("\"meters_per_unit\": 1", "\"meters_per_unit\": 1e999", 1);
        assert_ne!(inf_text, json);
        let inf = lint_native_text("inf.json", &inf_text);
        assert!(!inf.ok);
        assert_eq!(inf.errors[0].code, "non-finite");

        let nan_text = json.replacen("\"meters_per_unit\": 1", "\"meters_per_unit\": NaN", 1);
        assert_ne!(nan_text, json);
        let nan = lint_native_text("nan.json", &nan_text);
        assert!(!nan.ok);
        assert_eq!(nan.errors[0].code, "json-syntax");

        let missing_version = json.replacen("\"schema_version\": 1,", "", 1);
        let missing = lint_native_text("missing.json", &missing_version);
        assert!(!missing.ok);
        assert_eq!(missing.errors[0].code, "missing-field");
    }

    #[test]
    fn native_asset_reports_broken_reference_and_duplicate_names() {
        let mut asset = valid_asset();
        asset.materials.push(material("mat", "Shared"));
        asset.materials.push(material("mat2", "Shared"));
        if let Some(mesh) = asset.mesh.as_mut() {
            mesh.submeshes.push(NativeSubmesh {
                material: "mat".into(),
                index_start: 0,
                index_count: 3,
            });
        }
        let json = asset.to_json_str().unwrap();
        let report = lint_native_text("dup.json", &json);
        assert!(!report.ok);
        assert!(report
            .errors
            .iter()
            .any(|d| d.code == "duplicate-name" && d.path == "materials[1].name"));
        assert!(report.warnings.iter().any(|d| d.code == "unused-material"));

        let broken_text = json.replacen("\"material\": \"mat\"", "\"material\": \"ghost\"", 1);
        assert_ne!(broken_text, json);
        let broken = lint_native_text("broken-ref.json", &broken_text);
        assert!(!broken.ok);
        assert_eq!(broken.errors[0].code, "broken-reference");
        assert_eq!(broken.errors[0].path, "mesh.submeshes[0].material");
    }

    #[test]
    fn native_asset_reports_empty_and_degenerate_geometry() {
        let mut empty = NativeAsset::new("empty", "Empty").unwrap();
        empty.mesh = Some(NativeMesh {
            id: "mesh".into(),
            vertices: Vec::new(),
            uvs: Vec::new(),
            normals: None,
            indices: Vec::new(),
            submeshes: Vec::new(),
        });
        let empty_report = lint_native_text("empty.json", &empty.to_json_str().unwrap());
        assert!(!empty_report.ok);
        assert!(empty_report
            .errors
            .iter()
            .any(|d| d.code == "empty-geometry" && d.path == "mesh"));

        let mut degenerate = NativeAsset::new("deg", "Degenerate").unwrap();
        degenerate.mesh = Some(NativeMesh {
            id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            normals: None,
            indices: vec![0, 0, 1],
            submeshes: Vec::new(),
        });
        let report = lint_native_text("deg.json", &degenerate.to_json_str().unwrap());
        assert!(!report.ok);
        assert!(report
            .errors
            .iter()
            .any(|d| d.code == "degenerate-triangle" && d.path == "mesh.indices[0]"));

        let mut bad_count = NativeAsset::new("count", "Count").unwrap();
        bad_count.mesh = Some(NativeMesh {
            id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            normals: None,
            indices: vec![0, 1],
            submeshes: Vec::new(),
        });
        let report = lint_native_text("count.json", &bad_count.to_json_str().unwrap());
        assert!(!report.ok);
        assert!(report
            .errors
            .iter()
            .any(|d| d.code == "invalid-index-count"));

        let mut collinear = NativeAsset::new("flat", "Flat").unwrap();
        collinear.mesh = Some(NativeMesh {
            id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            uvs: vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
            normals: None,
            indices: vec![0, 1, 2],
            submeshes: Vec::new(),
        });
        let report = lint_native_text("flat.json", &collinear.to_json_str().unwrap());
        assert!(report.ok, "errors: {:?}", report.errors);
        assert!(report
            .warnings
            .iter()
            .any(|d| d.code == "zero-area-triangle"));
    }

    #[test]
    fn file_size_limit_and_io_errors_are_typed() {
        assert_eq!(MAX_LINT_FILE_BYTES, 64 * 1024 * 1024);
        let report = lint_text_with_limit(AssetKind::Native, "big.json", "{}", 1);
        assert!(!report.ok);
        assert_eq!(report.errors[0].code, "file-too-large");
        assert_eq!(report.errors[0].path, "$");
        assert!(report.errors[0].message.contains("лимит"));

        let missing = std::env::temp_dir().join(format!(
            "threetone-lint-missing-{}.json",
            std::process::id()
        ));
        let error = lint_scene_file(&missing).unwrap_err();
        assert!(matches!(error, LintError::Io { .. }));
        assert!(error.to_string().contains("не удалось прочитать"));
        let text = error.to_string();
        assert!(text.chars().any(|ch| matches!(ch, 'а'..='я' | 'А'..='Я')));
    }

    fn full_inspect_asset() -> NativeAsset {
        use crate::animation::{
            AnimationClip, EventMarker, Interpolation, LoopMode, ScalarKey, Track,
        };
        use crate::native_asset::{
            NativeAnimation, NativeSkeleton, NativeSkin, NativeSkinningMode,
        };
        use crate::skeleton::{JointLimits, RestJoint, SkeletonAsset};
        use crate::skinning::SkinWeights;

        let mesh = MeshAsset::from_obj(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        let mut asset = NativeAsset::from_mesh(&mesh, "demo", "Demo").unwrap();
        asset.materials.push(material("mat", "Stone"));
        if let Some(mesh_section) = asset.mesh.as_mut() {
            mesh_section.submeshes.push(NativeSubmesh {
                material: "mat".into(),
                index_start: 0,
                index_count: 3,
            });
        }
        let skeleton = SkeletonAsset::from_rest_pose(vec![
            RestJoint {
                name: "root".into(),
                parent: None,
                rest_local: crate::ga::Motor::identity(),
                deform: false,
                socket: true,
                limits: JointLimits::default(),
            },
            RestJoint {
                name: "spine".into(),
                parent: Some(0),
                rest_local: crate::ga::Motor::identity(),
                deform: true,
                socket: false,
                limits: JointLimits {
                    enabled: true,
                    ..JointLimits::default()
                },
            },
        ])
        .unwrap();
        asset.skeleton = Some(NativeSkeleton::from_skeleton(&skeleton, "skeleton").unwrap());
        asset.skin = Some(
            NativeSkin::new(
                "skin",
                "mesh",
                "skeleton",
                NativeSkinningMode::Lbs,
                vec![
                    SkinWeights::rigid(0),
                    SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
                    SkinWeights::rigid(1),
                ],
            )
            .unwrap(),
        );
        let clip = AnimationClip::new(
            "Idle",
            1.5,
            vec![Track::Scalar {
                target: 0,
                keys: vec![
                    ScalarKey {
                        time: 0.0,
                        value: 0.0,
                        interpolation: Interpolation::Linear,
                    },
                    ScalarKey {
                        time: 1.5,
                        value: 1.0,
                        interpolation: Interpolation::Linear,
                    },
                ],
            }],
            vec![EventMarker { time: 0.5, id: 3 }],
        )
        .unwrap();
        asset
            .animations
            .push(NativeAnimation::new("idle", LoopMode::Loop, clip).unwrap());
        asset.validate().unwrap();
        asset
    }

    #[test]
    fn native_skin_summary_counts_eight_influences() {
        let eight = crate::skinning::SkinWeights::canonicalize(&[
            (0, 0.125),
            (1, 0.125),
            (2, 0.125),
            (3, 0.125),
            (4, 0.125),
            (5, 0.125),
            (6, 0.125),
            (7, 0.125),
        ])
        .unwrap();
        let legacy = crate::skinning::SkinWeights::rigid(0);
        let skin = crate::native_asset::NativeSkin::new(
            "skin",
            "mesh",
            "skeleton",
            crate::native_asset::NativeSkinningMode::Lbs,
            vec![eight, legacy],
        )
        .unwrap();
        let summary = summarize_native_skin(Some(&skin));
        assert!(summary.present);
        assert_eq!(summary.weights, 2);
        assert_eq!(summary.total_influences, 9);
        assert_eq!(summary.max_influences, 8);
    }

    #[test]
    fn inspect_native_summarizes_full_asset_and_json_is_deterministic() {
        let asset = full_inspect_asset();
        let text = asset.to_json_str().unwrap();
        let first = inspect_native_text("full.native.json", &text);
        assert!(first.ok, "errors: {:?}", first.errors);
        assert_eq!(first.version, INSPECT_VERSION);
        assert_eq!(first.kind, AssetKind::Native);
        assert_eq!(first.schema, NATIVE_SCHEMA);
        assert_eq!(first.schema_version, u64::from(NATIVE_ASSET_VERSION));
        let native = first.native.as_ref().unwrap();
        assert_eq!(native.id, "demo");
        assert_eq!(native.name, "Demo");
        assert!(native.mesh.present);
        assert_eq!(native.mesh.vertices, 3);
        assert_eq!(native.mesh.triangles, 1);
        assert_eq!(native.mesh.submeshes, 1);
        assert!(native.skeleton.present);
        assert_eq!(native.skeleton.joints, 2);
        assert_eq!(native.skeleton.deform_joints, 1);
        assert_eq!(native.skeleton.socket_joints, 1);
        assert_eq!(native.skeleton.limits_enabled, 1);
        assert!(native.skin.present);
        assert_eq!(native.skin.mode.as_deref(), Some("lbs"));
        assert_eq!(native.skin.weights, 3);
        assert_eq!(native.skin.total_influences, 4);
        assert_eq!(native.skin.max_influences, 2);
        assert_eq!(native.materials.len(), 1);
        assert_eq!(native.materials[0].id, "mat");
        assert_eq!(native.animations.len(), 1);
        assert_eq!(native.animations[0].loop_mode, "loop");
        assert_eq!(native.animations[0].keys, 2);
        assert_eq!(native.animations[0].events, 1);
        assert_eq!(native.total_tracks, 1);
        assert_eq!(native.total_keys, 2);
        assert_eq!(native.total_events, 1);
        assert!((native.max_duration - 1.5).abs() < 1.0e-12);
        assert_eq!(first.counts.get("triangles"), Some(1));
        assert_eq!(first.counts.get("keys"), Some(2));

        let json_text = first.to_json_string().unwrap();
        let second = inspect_native_text("full.native.json", &text);
        assert_eq!(first, second);
        assert_eq!(json_text, second.to_json_string().unwrap());
        let parsed = json::parse(&json_text).unwrap();
        assert_eq!(parsed.get("kind").and_then(Json::as_str), Some("native"));
        assert_eq!(
            parsed.get("schema").and_then(Json::as_str),
            Some(NATIVE_SCHEMA)
        );
        assert_eq!(parsed.get("ok"), Some(&Json::Bool(true)));
        let details = parsed.get("details").unwrap();
        assert_eq!(
            details
                .get("mesh")
                .and_then(|value| value.get("triangles"))
                .and_then(Json::as_u64),
            Some(1)
        );
        assert_eq!(
            details
                .get("animations")
                .and_then(|value| value.get("keys"))
                .and_then(Json::as_u64),
            Some(2)
        );
        assert!(details
            .get("limits")
            .and_then(|value| value.get("max_vertices"))
            .and_then(Json::as_u64)
            .is_some());
        let summary = first.human_summary();
        assert!(summary.contains("native-ассет"));
        assert!(summary.contains("схема: native_asset v1"));
        assert!(summary.contains("клип idle (Idle)"));
    }

    fn synthetic_scene_text() -> String {
        use crate::environment_kit::{
            KitCollider, KitMaterial, KitModuleId, KitParams, KitTextureKind, SceneLayer,
        };
        use crate::ga::Motor;
        use crate::native_scene::{NativeMaterial, NativeObject, NativeScene};

        let scene = NativeScene {
            name: "inspect_scene".into(),
            seed: 7,
            materials: vec![NativeMaterial::from_kit(KitMaterial::Brick, 64, 11).unwrap()],
            objects: vec![
                NativeObject {
                    id: "floor".into(),
                    module: KitModuleId::ArdenPaving,
                    material: None,
                    transform: Motor::identity(),
                    layer: SceneLayer::Ground,
                    collider: Some(KitCollider::Box {
                        center: [0.0; 3],
                        half_extents: [1.0; 3],
                    }),
                    params: KitParams::default(),
                },
                NativeObject {
                    id: "trigger_zone".into(),
                    module: KitModuleId::ArdenTorch,
                    material: Some(KitMaterial::Brick),
                    transform: Motor::identity(),
                    layer: SceneLayer::Triggers,
                    collider: Some(KitCollider::Sphere {
                        center: [0.0; 3],
                        radius: 1.0,
                    }),
                    params: KitParams::default(),
                },
            ],
            lights: Vec::new(),
            particles: Vec::new(),
            terrain: None,
            sky: None,
            lighting: None,
            waters: Vec::new(),
            dynamics: Vec::new(),
        };
        assert!(scene.materials[0].texture == Some(KitTextureKind::Brick));
        scene.to_json_string().unwrap()
    }

    #[test]
    fn inspect_scene_summarizes_layers_colliders_triggers_anchors_and_materials() {
        let text = synthetic_scene_text();
        let first = inspect_scene_text("scene.native.json", &text);
        assert!(first.ok, "errors: {:?}", first.errors);
        assert_eq!(first.kind, AssetKind::Scene);
        assert_eq!(first.schema, SCENE_FORMAT);
        assert_eq!(first.schema_version, SCENE_VERSION);
        let scene = first.scene.as_ref().unwrap();
        assert_eq!(scene.name, "inspect_scene");
        assert_eq!(scene.seed, 7);
        assert_eq!(scene.objects, 2);
        assert_eq!(scene.layers.get("ground"), Some(&1));
        assert_eq!(scene.layers.get("triggers"), Some(&1));
        assert_eq!(scene.layers.get("props"), Some(&0));
        assert_eq!(scene.layers.len(), SceneLayer::ALL.len());
        assert_eq!(scene.colliders.total, 2);
        assert_eq!(scene.colliders.boxes, 1);
        assert_eq!(scene.colliders.spheres, 1);
        assert_eq!(scene.triggers, vec!["trigger_zone".to_owned()]);
        assert_eq!(scene.anchors.build_failures, 0);
        assert_eq!(
            scene.anchors.total,
            scene.anchors.light
                + scene.anchors.particles
                + scene.anchors.interaction
                + scene.anchors.socket
        );
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.materials[0].id, "brick");
        assert_eq!(scene.materials[0].texture.as_deref(), Some("brick"));
        assert_eq!(scene.materials[0].texture_size, 64);
        assert!(!scene.has_terrain);
        assert_eq!(first.counts.get("objects"), Some(2));
        assert_eq!(first.counts.get("triggers"), Some(1));

        let json_text = first.to_json_string().unwrap();
        let second = inspect_scene_text("scene.native.json", &text);
        assert_eq!(first, second);
        assert_eq!(json_text, second.to_json_string().unwrap());
        let parsed = json::parse(&json_text).unwrap();
        assert_eq!(
            parsed.get("schema").and_then(Json::as_str),
            Some(SCENE_FORMAT)
        );
        let details = parsed.get("details").unwrap();
        assert_eq!(
            details
                .get("triggers")
                .and_then(Json::as_array)
                .map(<[Json]>::len),
            Some(1)
        );
        assert_eq!(
            details
                .get("colliders")
                .and_then(|value| value.get("total"))
                .and_then(Json::as_u64),
            Some(2)
        );
        let summary = first.human_summary();
        assert!(summary.contains("сцена"));
        assert!(summary.contains("триггеры: 1 [trigger_zone]"));
        assert!(summary.contains("схема: 3tone.native_scene v1"));
    }

    #[test]
    fn inspect_reports_invalid_inputs_and_limits_without_details() {
        let broken_scene = inspect_scene_text("broken.json", "{ \"format\": ");
        assert!(!broken_scene.ok);
        assert!(broken_scene.scene.is_none());
        assert_eq!(broken_scene.errors[0].code, "json-syntax");
        let broken_json = json::parse(&broken_scene.to_json_string().unwrap()).unwrap();
        assert_eq!(broken_json.get("details"), Some(&Json::Null));

        let non_finite = inspect_scene_text(
            "inf.json",
            &REAL_SCENE.replacen("\"seed\": 20261230", "\"seed\": 1e999", 1),
        );
        assert!(!non_finite.ok);
        assert_eq!(non_finite.errors[0].code, "non-finite");

        let bad_native = inspect_native_text("bad.json", "{}");
        assert!(!bad_native.ok);
        assert!(bad_native.native.is_none());
        assert_eq!(bad_native.errors[0].code, "missing-field");

        let too_large = inspect_text_with_limit(AssetKind::Native, "big.json", "{}", 1);
        assert!(!too_large.ok);
        assert!(too_large.native.is_none());
        assert_eq!(too_large.errors[0].code, "file-too-large");

        let missing = std::env::temp_dir().join(format!(
            "threetone-inspect-missing-{}.json",
            std::process::id()
        ));
        let error = inspect_native_file(&missing).unwrap_err();
        assert!(matches!(error, InspectError::Io { .. }));
        assert!(error.to_string().contains("не удалось прочитать"));
    }
}
