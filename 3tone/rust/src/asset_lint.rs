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

use crate::json::{self, JsonError, Value as Json};
use crate::native_asset::{NativeAsset, NativeAssetError};
use crate::native_scene::{NativeScene, NativeSceneError};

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
}
