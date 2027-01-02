use std::fs;
use std::path::{Path, PathBuf};

#[cfg(test)]
use threetone::locale::overflow_ratio;
use threetone::locale::{
    display_units, fits_ui_width, pseudo_localize, Locale, LocaleError, PseudoLocaleMode,
    StringCatalog,
};

use crate::lang;

/// Default UI width limit (display units) for overflow QA.
pub const DEFAULT_WIDTH_LIMIT_UNITS: usize = 24;
/// Minimum allowed width limit.
pub const MIN_WIDTH_LIMIT_UNITS: usize = 4;
/// Maximum allowed width limit.
pub const MAX_WIDTH_LIMIT_UNITS: usize = 256;
/// Maximum filter length in bytes.
pub const MAX_FILTER_BYTES: usize = 128;
/// Maximum rows shown in the list UI.
pub const MAX_VISIBLE_ROWS: usize = 256;
/// Relative export path inside a project directory.
pub const CATALOG_RELATIVE_PATH: &str = "scripts/strings.catalog.ogon";
/// Catalog name/id used for editor strings export.
pub const CATALOG_NAME: &str = "3tone.editor.strings";

/// One editor string entry snapshot (key + RU/EN values).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LocEntry {
    pub key: &'static str,
    pub ru: &'static str,
    pub en: &'static str,
}

/// Overflow report for one entry at the current width limit.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub struct LocOverflowRow {
    pub index: usize,
    pub key: &'static str,
    pub locale: Locale,
    pub units: usize,
    pub ratio: f32,
}

/// Summary counters for the localization QA view.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LocSummary {
    pub total: usize,
    pub empty_count: usize,
    pub same_ru_en_count: usize,
    pub overflow_count: usize,
    pub longest_key: Option<&'static str>,
    pub longest_ru_units: usize,
    pub longest_en_units: usize,
}

/// Localization QA workspace state.
#[derive(Clone, Debug)]
pub struct LocalizationState {
    entries: Vec<LocEntry>,
    filter: String,
    selected: usize,
    width_limit: usize,
    pseudo_mode: PseudoLocaleMode,
    status: String,
    last_error: Option<String>,
    last_export_path: Option<PathBuf>,
}

impl Default for LocalizationState {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalizationState {
    /// Creates state from the built-in editor string table.
    #[must_use]
    pub fn new() -> Self {
        let entries = lang::all_entries()
            .iter()
            .map(|(key, ru, en)| LocEntry { key, ru, en })
            .collect::<Vec<_>>();
        Self {
            entries,
            filter: String::new(),
            selected: 0,
            width_limit: DEFAULT_WIDTH_LIMIT_UNITS,
            pseudo_mode: PseudoLocaleMode::Accented,
            status: String::new(),
            last_error: None,
            last_export_path: None,
        }
    }

    #[must_use]
    pub fn entries(&self) -> &[LocEntry] {
        &self.entries
    }

    #[must_use]
    pub fn filter(&self) -> &str {
        &self.filter
    }

    #[must_use]
    pub fn selected(&self) -> usize {
        self.selected
    }

    #[must_use]
    pub fn width_limit(&self) -> usize {
        self.width_limit
    }

    #[cfg(test)]
    #[must_use]
    pub fn pseudo_mode(&self) -> PseudoLocaleMode {
        self.pseudo_mode
    }

    #[must_use]
    pub fn status(&self) -> &str {
        &self.status
    }

    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    #[must_use]
    pub fn last_export_path(&self) -> Option<&Path> {
        self.last_export_path.as_deref()
    }

    pub fn set_error(&mut self, status: impl Into<String>, err: impl Into<String>) {
        self.status = status.into();
        self.last_error = Some(err.into());
    }

    /// Sets filter text (clamped to [`MAX_FILTER_BYTES`], control chars removed).
    pub fn set_filter(&mut self, text: &str) {
        self.filter = sanitize_filter(text);
        self.clamp_selection();
    }

    pub fn clear_filter(&mut self) {
        self.filter.clear();
        self.clamp_selection();
    }

    #[cfg(test)]
    pub fn set_width_limit(&mut self, value: usize) {
        self.width_limit = value.clamp(MIN_WIDTH_LIMIT_UNITS, MAX_WIDTH_LIMIT_UNITS);
    }

    pub fn step_width_limit(&mut self, delta: isize) {
        let current = self.width_limit as isize;
        let next = current.saturating_add(delta);
        let next = if next < MIN_WIDTH_LIMIT_UNITS as isize {
            MIN_WIDTH_LIMIT_UNITS as isize
        } else if next > MAX_WIDTH_LIMIT_UNITS as isize {
            MAX_WIDTH_LIMIT_UNITS as isize
        } else {
            next
        };
        self.width_limit = next as usize;
    }

    pub fn toggle_pseudo_mode(&mut self) {
        self.pseudo_mode = match self.pseudo_mode {
            PseudoLocaleMode::Accented => PseudoLocaleMode::Bracketed,
            PseudoLocaleMode::Bracketed => PseudoLocaleMode::Accented,
        };
    }

    /// Returns indices of entries matching the current filter (bounded).
    #[must_use]
    pub fn filtered_indices(&self) -> Vec<usize> {
        let needle = self.filter.trim().to_ascii_lowercase();
        let mut out = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            if !needle.is_empty() {
                let key = entry.key.to_ascii_lowercase();
                let ru = entry.ru.to_ascii_lowercase();
                let en = entry.en.to_ascii_lowercase();
                if !key.contains(&needle) && !ru.contains(&needle) && !en.contains(&needle) {
                    continue;
                }
            }
            out.push(index);
            if out.len() >= MAX_VISIBLE_ROWS {
                break;
            }
        }
        out
    }

    pub fn clamp_selection(&mut self) {
        let filtered = self.filtered_indices();
        if filtered.is_empty() {
            self.selected = 0;
            return;
        }
        if filtered.contains(&self.selected) {
            return;
        }
        self.selected = filtered[0];
    }

    pub fn select_index(&mut self, index: usize) {
        if index < self.entries.len() {
            self.selected = index;
        }
    }

    #[cfg(test)]
    pub fn select_next_filtered(&mut self) {
        let filtered = self.filtered_indices();
        if filtered.is_empty() {
            self.selected = 0;
            return;
        }
        if let Some(pos) = filtered.iter().position(|idx| *idx == self.selected) {
            let next = (pos + 1).min(filtered.len().saturating_sub(1));
            self.selected = filtered[next];
        } else {
            self.selected = filtered[0];
        }
    }

    #[must_use]
    pub fn selected_entry(&self) -> Option<LocEntry> {
        self.entries.get(self.selected).copied()
    }

    #[must_use]
    pub fn summary(&self) -> LocSummary {
        let mut summary = LocSummary {
            total: self.entries.len(),
            ..LocSummary::default()
        };
        let mut longest_total = 0usize;
        for entry in &self.entries {
            let ru_units = display_units(entry.ru);
            let en_units = display_units(entry.en);
            if entry.ru.is_empty() || entry.en.is_empty() {
                summary.empty_count += 1;
            }
            if entry.ru == entry.en {
                summary.same_ru_en_count += 1;
            }
            if ru_units > summary.longest_ru_units {
                summary.longest_ru_units = ru_units;
            }
            if en_units > summary.longest_en_units {
                summary.longest_en_units = en_units;
            }
            let max_units = ru_units.max(en_units);
            if max_units > longest_total {
                longest_total = max_units;
                summary.longest_key = Some(entry.key);
            }
            if !fits_ui_width(entry.ru, self.width_limit)
                || !fits_ui_width(entry.en, self.width_limit)
            {
                summary.overflow_count += 1;
            }
        }
        summary
    }

    /// Returns overflowing entries (bounded) for the current width limit.
    #[cfg(test)]
    #[must_use]
    pub fn overflow_rows(&self) -> Vec<LocOverflowRow> {
        let mut rows = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            self.push_overflow_row(&mut rows, index, entry, Locale::Ru, entry.ru);
            self.push_overflow_row(&mut rows, index, entry, Locale::En, entry.en);
            if rows.len() >= MAX_VISIBLE_ROWS {
                break;
            }
        }
        rows
    }

    #[cfg(test)]
    fn push_overflow_row(
        &self,
        rows: &mut Vec<LocOverflowRow>,
        index: usize,
        entry: &LocEntry,
        locale: Locale,
        text: &str,
    ) {
        if fits_ui_width(text, self.width_limit) {
            return;
        }
        let ratio = overflow_ratio(text, self.width_limit).unwrap_or(0.0);
        rows.push(LocOverflowRow {
            index,
            key: entry.key,
            locale,
            units: display_units(text),
            ratio,
        });
    }

    /// Pseudo-localize text for preview, returning an error string on failure.
    pub fn pseudo_preview(&self, text: &str) -> Result<String, String> {
        pseudo_localize(text, self.pseudo_mode).map_err(|e| locale_error_string(&e))
    }

    /// Pseudo preview for the selected entry (RU/EN).
    #[must_use]
    pub fn selected_pseudo_preview(&self) -> Option<(String, String)> {
        let entry = self.selected_entry()?;
        let ru = self.pseudo_preview(entry.ru).ok()?;
        let en = self.pseudo_preview(entry.en).ok()?;
        Some((ru, en))
    }

    /// Builds a `StringCatalog` for all editor strings (RU/EN).
    pub fn build_catalog(&self) -> Result<StringCatalog, String> {
        let mut catalog = StringCatalog::new(CATALOG_NAME).map_err(|e| locale_error_string(&e))?;
        for entry in &self.entries {
            catalog
                .set(entry.key, Locale::Ru, entry.ru)
                .map_err(|e| locale_error_string(&e))?;
            catalog
                .set(entry.key, Locale::En, entry.en)
                .map_err(|e| locale_error_string(&e))?;
        }
        catalog.validate().map_err(|e| locale_error_string(&e))?;
        Ok(catalog)
    }

    /// Exports the editor string catalog to `scripts/strings.catalog.ogon` under project dir.
    ///
    /// Writes atomically (temp file + rename). No JSON import is performed.
    pub fn export_catalog(&mut self, project_dir: Option<&Path>) -> Result<PathBuf, String> {
        let Some(project_dir) = project_dir else {
            let err = "no project directory".to_string();
            self.set_error("Localization export failed", err.clone());
            return Err(err);
        };
        let catalog = match self.build_catalog() {
            Ok(catalog) => catalog,
            Err(err) => {
                self.set_error("Localization export failed", err.clone());
                return Err(err);
            }
        };
        let ogon = match catalog.to_ogon_string() {
            Ok(text) => text,
            Err(err) => {
                let msg = locale_error_string(&err);
                self.set_error("Localization export failed", msg.clone());
                return Err(msg);
            }
        };
        let out_path = project_dir.join(CATALOG_RELATIVE_PATH);
        if let Err(err) = write_atomic_text(&out_path, &ogon) {
            self.set_error("Localization export failed", err.clone());
            return Err(err);
        }
        self.last_export_path = Some(out_path.clone());
        self.status = format!("Catalog exported: {}", out_path.display());
        self.last_error = None;
        Ok(out_path)
    }
}

fn sanitize_filter(text: &str) -> String {
    let mut out = String::new();
    for ch in text.chars() {
        if out.len() >= MAX_FILTER_BYTES {
            break;
        }
        if ch.is_control() {
            continue;
        }
        let mut buf = [0u8; 4];
        let encoded = ch.encode_utf8(&mut buf);
        if out.len() + encoded.len() > MAX_FILTER_BYTES {
            break;
        }
        out.push_str(encoded);
    }
    out
}

fn locale_error_string(err: &LocaleError) -> String {
    err.to_string()
}

fn write_atomic_text(path: &Path, text: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "invalid export path".to_string())?;
    fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| "invalid export file name".to_string())?;
    let tmp_name = format!(".{file_name}.tmp");
    let tmp_path = parent.join(tmp_name);
    fs::write(&tmp_path, text).map_err(|e| format!("write {}: {e}", tmp_path.display()))?;
    if path.exists() {
        // On Windows rename fails if target exists; remove target first.
        fs::remove_file(path).map_err(|e| format!("replace {}: {e}", path.display()))?;
    }
    fs::rename(&tmp_path, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("threetone_loc_ui_{name}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn localization_state_has_all_entries_and_valid_selection() {
        let mut state = LocalizationState::new();
        assert!(!state.entries().is_empty());
        assert!(state.selected() < state.entries().len());
        let summary = state.summary();
        assert_eq!(summary.total, state.entries().len());
        state.select_next_filtered();
        assert!(state.selected() < state.entries().len());
    }

    #[test]
    fn filter_selects_and_clamps() {
        let mut state = LocalizationState::new();
        let total = state.entries().len();
        state.set_filter("panel_viewport");
        let filtered = state.filtered_indices();
        assert!(!filtered.is_empty());
        assert!(filtered.len() <= total);
        state.select_index(filtered[0]);
        assert_eq!(state.selected(), filtered[0]);
        state.set_filter("zzzz_no_match_zzzz");
        assert!(state.filtered_indices().is_empty());
        state.clamp_selection();
        assert_eq!(state.selected(), 0);
    }

    #[test]
    fn overflow_and_pseudo_preview_work() {
        let mut state = LocalizationState::new();
        state.set_width_limit(4);
        let summary = state.summary();
        assert!(summary.overflow_count > 0);
        let rows = state.overflow_rows();
        assert!(!rows.is_empty());
        let preview = state.selected_pseudo_preview();
        assert!(preview.is_some());
        let (ru, en) = preview.unwrap_or_default();
        assert!(!ru.is_empty());
        assert!(!en.is_empty());
    }

    #[test]
    fn export_catalog_writes_valid_ogon() {
        let mut state = LocalizationState::new();
        let dir = temp_dir("export");
        let path = state
            .export_catalog(Some(&dir))
            .expect("export should succeed");
        assert!(path.exists());
        let text = fs::read_to_string(&path).expect("read exported catalog");
        let parsed = StringCatalog::from_ogon_string(&text).expect("parse exported catalog");
        assert_eq!(parsed.len(), state.entries().len());
        assert!(parsed.get("panel_viewport", Locale::Ru).is_some());
        assert!(parsed.get("panel_viewport", Locale::En).is_some());
        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_without_project_dir_reports_error() {
        let mut state = LocalizationState::new();
        let err = state.export_catalog(None).expect_err("must fail");
        assert!(!err.is_empty());
        assert!(state.last_error().is_some());
    }

    #[test]
    fn pseudo_and_width_limit_controls_are_bounded() {
        let mut state = LocalizationState::new();
        state.set_width_limit(0);
        assert_eq!(state.width_limit(), MIN_WIDTH_LIMIT_UNITS);
        state.set_width_limit(9999);
        assert_eq!(state.width_limit(), MAX_WIDTH_LIMIT_UNITS);
        let before = state.pseudo_mode();
        state.toggle_pseudo_mode();
        assert_ne!(state.pseudo_mode(), before);
    }
}
