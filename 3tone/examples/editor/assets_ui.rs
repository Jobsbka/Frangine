use std::fs;
use std::path::{Path, PathBuf};

use threetone::asset_pipeline::{
    import_asset, reimport_plan, scan_assets, validate_manifest, write_manifest_atomic, AssetEntry,
    AssetId, AssetManifest, ReimportAction, ReimportPlan,
};

use crate::model::EditorModel;

pub const MAX_DISPLAY_ROWS: usize = 2048;
pub const MAX_STATUS_CHARS: usize = 512;
pub const MAX_IMPORT_SOURCE_CHARS: usize = 1024;
pub const MANIFEST_FILE_NAME: &str = "manifest.ogon";

#[derive(Clone, Debug)]
pub struct AssetBrowserState {
    pub manifest: AssetManifest,
    pub selected: Option<AssetId>,
    pub status: String,
    pub last_error: Option<String>,
    pub dirty: bool,
    pub scroll: usize,
    pub filter: String,
    pub import_source: String,
    pub import_overwrite: bool,
    pub last_reimport: Option<ReimportSummary>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReimportSummary {
    pub up_to_date: usize,
    pub changed: usize,
    pub missing: usize,
    pub added: usize,
}

impl ReimportSummary {
    #[must_use]
    pub fn from_plan(plan: &ReimportPlan) -> Self {
        let mut summary = Self::default();
        for entry in &plan.entries {
            match entry.action {
                ReimportAction::UpToDate => summary.up_to_date += 1,
                ReimportAction::Changed => summary.changed += 1,
                ReimportAction::Missing => summary.missing += 1,
                ReimportAction::Added => summary.added += 1,
            }
        }
        summary
    }
}

impl AssetBrowserState {
    #[must_use]
    pub fn new(project_dir: &Path) -> Self {
        let (project_id, project_name) = project_identity(project_dir);
        Self {
            manifest: AssetManifest::new(project_id, project_name),
            selected: None,
            status: String::new(),
            last_error: None,
            dirty: false,
            scroll: 0,
            filter: String::new(),
            import_source: String::new(),
            import_overwrite: false,
            last_reimport: None,
        }
    }

    pub fn reset_for_project(&mut self, project_dir: &Path) {
        let (project_id, project_name) = project_identity(project_dir);
        self.manifest = AssetManifest::new(project_id, project_name);
        self.selected = None;
        self.status.clear();
        self.last_error = None;
        self.dirty = false;
        self.scroll = 0;
        self.filter.clear();
        self.import_source.clear();
        self.import_overwrite = false;
        self.last_reimport = None;
    }

    #[must_use]
    pub fn manifest_path(project_dir: &Path) -> PathBuf {
        project_dir.join("assets").join(MANIFEST_FILE_NAME)
    }

    pub fn sync_project_identity(&mut self, project_dir: &Path) {
        let (project_id, project_name) = project_identity(project_dir);
        self.manifest.project_id = project_id;
        self.manifest.project_name = project_name;
    }

    pub fn load_manifest_from_disk(&mut self, project_dir: &Path) -> Result<bool, String> {
        let path = Self::manifest_path(project_dir);
        if !path.exists() {
            return Ok(false);
        }
        let meta = fs::symlink_metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("{}: not a regular file", path.display()));
        }
        let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let manifest = AssetManifest::from_ogon_str(&text).map_err(|e| e.to_string())?;
        self.manifest = manifest;
        self.clamp_selection();
        self.dirty = false;
        Ok(true)
    }

    pub fn refresh_scan(&mut self, project_dir: &Path) -> Result<usize, String> {
        self.sync_project_identity(project_dir);
        let manifest = scan_assets(
            project_dir,
            self.manifest.project_id.clone(),
            self.manifest.project_name.clone(),
        )
        .map_err(|e| e.to_string())?;
        let count = manifest.entries.len();
        self.manifest = manifest;
        self.clamp_selection();
        self.dirty = true;
        self.last_error = None;
        Ok(count)
    }

    pub fn validate(&mut self) -> Result<(), String> {
        validate_manifest(&self.manifest).map_err(|e| e.to_string())
    }

    pub fn save_manifest(&mut self, project_dir: &Path) -> Result<PathBuf, String> {
        self.sync_project_identity(project_dir);
        let path = Self::manifest_path(project_dir);
        write_manifest_atomic(&path, &self.manifest).map_err(|e| e.to_string())?;
        self.dirty = false;
        self.last_error = None;
        Ok(path)
    }

    pub fn reimport(&mut self, project_dir: &Path) -> Result<ReimportSummary, String> {
        let plan = reimport_plan(&self.manifest, project_dir).map_err(|e| e.to_string())?;
        let summary = ReimportSummary::from_plan(&plan);
        self.last_reimport = Some(summary);
        self.last_error = None;
        Ok(summary)
    }

    pub fn import_source_path(&mut self, project_dir: &Path) -> Result<AssetEntry, String> {
        let source_raw = self.import_source.trim();
        if source_raw.is_empty() {
            return Err("import source path is empty".to_owned());
        }
        if source_raw.len() > MAX_IMPORT_SOURCE_CHARS {
            return Err("import source path is too long".to_owned());
        }
        let source = PathBuf::from(source_raw);
        let result = if self.import_overwrite {
            let file_name = source
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| "import source file name is not valid UTF-8".to_owned())?;
            let options = threetone::asset_pipeline::ImportAssetOptions {
                dest_relative_path: file_name.to_owned(),
                kind_hint: None,
                overwrite: true,
                imported_from: Some(path_display_string(&source)),
                version: 1,
            };
            threetone::asset_pipeline::import_asset_with_options(&source, project_dir, &options)
                .map_err(|e| e.to_string())?
        } else {
            import_asset(&source, project_dir, None).map_err(|e| e.to_string())?
        };
        let entry = result.entry.clone();
        self.manifest
            .entries
            .insert(entry.id.clone(), entry.clone());
        self.sync_project_identity(project_dir);
        if let Err(err) = validate_manifest(&self.manifest) {
            self.manifest.entries.remove(&entry.id);
            return Err(err.to_string());
        }
        self.selected = Some(entry.id.clone());
        self.dirty = true;
        self.last_error = None;
        Ok(entry)
    }

    pub fn select(&mut self, id: Option<AssetId>) {
        self.selected = id;
    }

    #[must_use]
    pub fn selected_entry(&self) -> Option<&AssetEntry> {
        let id = self.selected.as_ref()?;
        self.manifest.entries.get(id)
    }

    pub fn clamp_selection(&mut self) {
        let Some(selected) = self.selected.clone() else {
            return;
        };
        if !self.manifest.entries.contains_key(&selected) {
            self.selected = None;
        }
    }

    #[must_use]
    pub fn visible_entries(&self) -> Vec<&AssetEntry> {
        let filter = self.filter.trim().to_ascii_lowercase();
        let mut out: Vec<&AssetEntry> = self
            .manifest
            .entries
            .values()
            .filter(|entry| {
                if filter.is_empty() {
                    return true;
                }
                let hay = format!(
                    "{} {} {}",
                    entry.id.as_str(),
                    entry.kind.as_str(),
                    entry.path
                )
                .to_ascii_lowercase();
                hay.contains(&filter)
            })
            .take(MAX_DISPLAY_ROWS)
            .collect();
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.manifest
            .entries
            .values()
            .map(|e| e.size)
            .fold(0u64, u64::saturating_add)
    }

    pub fn set_status(&mut self, ok: bool, message: String) {
        let mut msg = message;
        if msg.len() > MAX_STATUS_CHARS {
            msg.truncate(MAX_STATUS_CHARS);
            msg.push_str("...");
        }
        if ok {
            self.last_error = None;
            self.status = msg;
        } else {
            self.last_error = Some(msg.clone());
            self.status = msg;
        }
    }
}

fn project_identity(project_dir: &Path) -> (String, String) {
    let name = project_dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("project")
        .to_owned();
    let id = sanitize_id(&name);
    (id, name)
}

fn sanitize_id(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars() {
        let c = if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' || ch == '.' {
            ch
        } else {
            '_'
        };
        out.push(c);
        if out.len() >= 64 {
            break;
        }
    }
    let trimmed = out.trim_matches('_').to_owned();
    if trimmed.is_empty() {
        "project".to_owned()
    } else {
        trimmed
    }
}

fn path_display_string(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

pub fn short_hash(hash: &str) -> String {
    const PREFIX: &str = "fnv1a64:";
    if let Some(rest) = hash.strip_prefix(PREFIX) {
        let short: String = rest.chars().take(8).collect();
        return format!("{PREFIX}{short}");
    }
    hash.chars().take(16).collect()
}

// --- EditorModel actions (called from UI) ---

pub fn refresh_assets(model: &mut EditorModel) {
    let dir = model.project_dir.clone();
    match model.asset_browser.refresh_scan(&dir) {
        Ok(count) => {
            let msg = format!("Assets scanned: {count}");
            model.asset_browser.set_status(true, msg.clone());
            model.log_info(&msg);
        }
        Err(err) => {
            let msg = format!("Asset scan failed: {err}");
            model.asset_browser.set_status(false, msg.clone());
            model.log_error(&msg);
        }
    }
}

pub fn validate_assets(model: &mut EditorModel) {
    match model.asset_browser.validate() {
        Ok(()) => {
            let msg = "Asset manifest is valid".to_owned();
            model.asset_browser.set_status(true, msg.clone());
            model.log_info(&msg);
        }
        Err(err) => {
            let msg = format!("Asset manifest invalid: {err}");
            model.asset_browser.set_status(false, msg.clone());
            model.log_error(&msg);
        }
    }
}

pub fn save_assets_manifest(model: &mut EditorModel) {
    let dir = model.project_dir.clone();
    match model.asset_browser.save_manifest(&dir) {
        Ok(path) => {
            let msg = format!("Asset manifest saved: {}", path.display());
            model.asset_browser.set_status(true, msg.clone());
            model.log_info(&msg);
        }
        Err(err) => {
            let msg = format!("Asset manifest save failed: {err}");
            model.asset_browser.set_status(false, msg.clone());
            model.log_error(&msg);
        }
    }
}

pub fn reimport_assets(model: &mut EditorModel) {
    let dir = model.project_dir.clone();
    match model.asset_browser.reimport(&dir) {
        Ok(summary) => {
            let msg = format!(
                "Reimport plan: changed={}, missing={}, added={}, up_to_date={}",
                summary.changed, summary.missing, summary.added, summary.up_to_date
            );
            model.asset_browser.set_status(true, msg.clone());
            model.log_info(&msg);
        }
        Err(err) => {
            let msg = format!("Reimport plan failed: {err}");
            model.asset_browser.set_status(false, msg.clone());
            model.log_error(&msg);
        }
    }
}

pub fn import_asset_source(model: &mut EditorModel) {
    let dir = model.project_dir.clone();
    match model.asset_browser.import_source_path(&dir) {
        Ok(entry) => {
            let msg = format!("Asset imported: {} ({})", entry.path, entry.id);
            model.asset_browser.set_status(true, msg.clone());
            model.log_info(&msg);
        }
        Err(err) => {
            let msg = format!("Asset import failed: {err}");
            model.asset_browser.set_status(false, msg.clone());
            model.log_error(&msg);
        }
    }
}

pub fn use_selected_content_as_import_source(model: &mut EditorModel) {
    let Some(item) = model.content.selected_item() else {
        model
            .asset_browser
            .set_status(false, "No content item selected".to_owned());
        return;
    };
    match &item.source {
        crate::model::ContentSource::File(path) => {
            let mut text = path.to_string_lossy().replace('\\', "/");
            if text.len() > MAX_IMPORT_SOURCE_CHARS {
                text.truncate(MAX_IMPORT_SOURCE_CHARS);
            }
            model.asset_browser.import_source = text;
            model
                .asset_browser
                .set_status(true, "Import source set from content selection".to_owned());
        }
        crate::model::ContentSource::Builtin => {
            model.asset_browser.set_status(
                false,
                "Selected content item is builtin (no file path)".to_owned(),
            );
        }
    }
}

pub fn clear_import_source(model: &mut EditorModel) {
    model.asset_browser.import_source.clear();
    model.asset_browser.import_overwrite = false;
}

pub fn toggle_import_overwrite(model: &mut EditorModel) {
    model.asset_browser.import_overwrite = !model.asset_browser.import_overwrite;
}

pub fn select_asset(model: &mut EditorModel, id: Option<AssetId>) {
    model.asset_browser.select(id);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use threetone::asset_pipeline::AssetKind;

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let mut dir = std::env::temp_dir();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        dir.push(format!(
            "threetone_asset_ui_{name}_{}_{}",
            std::process::id(),
            n
        ));
        dir
    }

    fn write_file(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("mkdir");
        }
        fs::write(path, bytes).expect("write");
    }

    #[test]
    fn refresh_scan_is_deterministic_and_selects() {
        let dir = temp_dir("scan");
        write_file(&dir.join("assets/b.png"), b"b");
        write_file(&dir.join("assets/a.ogon"), b"a");
        let mut state = AssetBrowserState::new(&dir);
        let count = state.refresh_scan(&dir).expect("scan");
        assert_eq!(count, 2);
        let ids: Vec<String> = state
            .visible_entries()
            .iter()
            .map(|e| e.id.as_str().to_owned())
            .collect();
        assert_eq!(ids, vec!["a.ogon".to_owned(), "b.png".to_owned()]);
        state.select(Some(AssetId::new("b.png").expect("id")));
        assert_eq!(state.selected_entry().expect("sel").path, "assets/b.png");
        let _ = state.refresh_scan(&dir).expect("scan2");
        assert_eq!(state.selected.as_ref().map(AssetId::as_str), Some("b.png"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_load_validate_roundtrip() {
        let dir = temp_dir("save");
        write_file(&dir.join("assets/tex.png"), b"tex");
        let mut state = AssetBrowserState::new(&dir);
        state.refresh_scan(&dir).expect("scan");
        state.validate().expect("valid");
        let path = state.save_manifest(&dir).expect("save");
        assert!(path.exists());
        let mut loaded = AssetBrowserState::new(&dir);
        let found = loaded.load_manifest_from_disk(&dir).expect("load");
        assert!(found);
        assert_eq!(loaded.manifest, state.manifest);
        write_file(&path, b"{\"bad\":true}");
        let mut bad = AssetBrowserState::new(&dir);
        let err = bad.load_manifest_from_disk(&dir).unwrap_err();
        assert!(!err.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reimport_detects_changes() {
        let dir = temp_dir("reimport");
        write_file(&dir.join("assets/a.png"), b"old");
        let mut state = AssetBrowserState::new(&dir);
        state.refresh_scan(&dir).expect("scan");
        state.save_manifest(&dir).expect("save");
        write_file(&dir.join("assets/a.png"), b"new");
        write_file(&dir.join("assets/b.wav"), b"wav");
        state.manifest.entries.insert(
            AssetId::new("gone.bin").expect("id"),
            AssetEntry {
                id: AssetId::new("gone.bin").expect("id"),
                kind: AssetKind::Other,
                path: "assets/gone.bin".to_owned(),
                size: 1,
                content_hash: threetone::asset_pipeline::fnv1a64_hex(b"x"),
                dependencies: Vec::new(),
                imported_from: None,
                version: 1,
            },
        );
        let summary = state.reimport(&dir).expect("reimport");
        assert_eq!(summary.changed, 1);
        assert_eq!(summary.added, 1);
        assert_eq!(summary.missing, 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_updates_manifest_and_rejects_bad_source() {
        let dir = temp_dir("import");
        fs::create_dir_all(dir.join("assets")).expect("mkdir");
        let src = dir.join("src.png");
        write_file(&src, b"png");
        let mut state = AssetBrowserState::new(&dir);
        state.import_source = src.display().to_string();
        let entry = state.import_source_path(&dir).expect("import");
        assert_eq!(entry.path, "assets/src.png");
        assert!(state.manifest.entries.contains_key(&entry.id));
        assert!(dir.join("assets/src.png").exists());
        assert!(state.dirty);

        let mut state2 = AssetBrowserState::new(&dir);
        state2.import_source = src.display().to_string();
        let err = state2.import_source_path(&dir).unwrap_err();
        assert!(!err.is_empty());

        let mut state3 = AssetBrowserState::new(&dir);
        state3.import_source = src.display().to_string();
        state3.import_overwrite = true;
        let entry3 = state3.import_source_path(&dir).expect("overwrite");
        assert_eq!(entry3.path, "assets/src.png");

        let mut state4 = AssetBrowserState::new(&dir);
        state4.import_source = "   ".to_owned();
        let err = state4.import_source_path(&dir).unwrap_err();
        assert!(err.contains("empty"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_manifest_does_not_panic() {
        let dir = temp_dir("bad");
        let path = dir.join("assets/manifest.ogon");
        write_file(&path, b"not ogon");
        let mut state = AssetBrowserState::new(&dir);
        let err = state.load_manifest_from_disk(&dir).unwrap_err();
        assert!(!err.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
