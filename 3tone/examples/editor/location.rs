//! Headless location / environment-kit state for the editor.
//!
//! Holds the current native scene, deterministic preset/seed generation,
//! transactional save/load and selected-object kit parameter editing. All methods
//! validate before replacing state and log localized outcome messages through the
//! editor model; UI and 3D preview are layered on top.

use std::fs;
use std::path::{Path, PathBuf};

use threetone::environment_kit::KitFamily;
use threetone::native_scene::{
    courtyard_u_prohoda, NativeObject, NativeScene, MAX_SCENE_NAME_CHARS,
};

/// Built-in artbook location presets shown in the Location panel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LocationPreset {
    /// Full DEMO-004 courtyard (Arden + Lior corner + nature/ruins).
    Courtyard,
    /// Arden architecture and props only.
    Arden,
    /// Lior corner modules only.
    Lior,
    /// Nature and ruins modules only.
    RuinsNature,
}

impl LocationPreset {
    /// All presets in deterministic order.
    pub const ALL: [Self; 4] = [Self::Courtyard, Self::Arden, Self::Lior, Self::RuinsNature];

    /// Russian display label.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::Courtyard => "Двор у Прохода",
            Self::Arden => "Арден",
            Self::Lior => "Лиор",
            Self::RuinsNature => "Руины/природа",
        }
    }

    /// Whether a module family belongs to this preset.
    #[must_use]
    pub const fn includes_family(self, family: KitFamily) -> bool {
        match self {
            Self::Courtyard => true,
            Self::Arden => matches!(family, KitFamily::Arden),
            Self::Lior => matches!(family, KitFamily::Lior),
            Self::RuinsNature => matches!(family, KitFamily::Nature | KitFamily::Ruins),
        }
    }

    /// Next preset in the cycle.
    #[must_use]
    pub fn next(self) -> Self {
        let index = Self::ALL
            .iter()
            .position(|preset| *preset == self)
            .unwrap_or(0);
        Self::ALL[(index + 1) % Self::ALL.len()]
    }
}

/// Kit parameter field edited in the Location inspector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LocationParamField {
    Scale,
    Moss,
    Glow,
    Variant,
}

/// Mutable location state owned by [`crate::model::EditorModel`].
pub struct LocationState {
    /// Whether the 3D viewport shows the location instead of the sample object.
    pub active: bool,
    /// Current validated native scene (kept intact on failed load/generate).
    pub scene: Option<NativeScene>,
    /// Index of the selected object in `scene.objects`.
    pub selected: usize,
    /// Current preset.
    pub preset: LocationPreset,
    /// Deterministic generator seed.
    pub seed: u64,
    /// Path used by OGON Save/Load.
    pub path: PathBuf,
    /// Monotonic revision incremented whenever the scene changes (preview upload key).
    pub revision: u64,
    /// Last status message for the panel.
    pub last_message: String,
    /// Whether the last action succeeded.
    pub last_ok: bool,
}

impl LocationState {
    /// Create location state with the canonical generated courtyard loaded.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        let seed = threetone::native_scene::courtyard::DEFAULT_SEED;
        let (scene, message) = match build_scene(LocationPreset::Courtyard, seed) {
            Ok(scene) => (Some(scene), "двор у Прохода сгенерирован".to_string()),
            Err(error) => (None, format!("ошибка генерации локации: {error}")),
        };
        Self {
            active: false,
            scene,
            selected: 0,
            preset: LocationPreset::Courtyard,
            seed,
            path,
            revision: 1,
            last_message: message,
            last_ok: true,
        }
    }

    /// Current scene, if generation/load succeeded.
    #[must_use]
    pub fn scene(&self) -> Option<&NativeScene> {
        self.scene.as_ref()
    }

    /// Selected object, if any.
    #[must_use]
    pub fn selected_object(&self) -> Option<&NativeObject> {
        let scene = self.scene.as_ref()?;
        if scene.objects.is_empty() {
            None
        } else {
            scene.objects.get(self.selected % scene.objects.len())
        }
    }

    /// Toggle viewport preview of the location.
    pub fn toggle_active(&mut self) {
        if self.scene.is_none() {
            let _ = self.regenerate(self.preset, self.seed);
        }
        self.active = !self.active;
        self.last_message = if self.active {
            "предпросмотр локации включён".to_string()
        } else {
            "предпросмотр локации выключен".to_string()
        };
        self.last_ok = true;
    }

    /// Regenerate the scene for `preset` and `seed`, replacing state only on success.
    pub fn regenerate(&mut self, preset: LocationPreset, seed: u64) -> Result<(), String> {
        let scene = build_scene(preset, seed)?;
        self.scene = Some(scene);
        self.preset = preset;
        self.seed = seed;
        self.selected = 0;
        self.revision = self.revision.wrapping_add(1).max(1);
        self.last_message = format!(
            "сгенерировано: {} ({} объектов), seed {}",
            preset.label_ru(),
            self.object_count(),
            seed
        );
        self.last_ok = true;
        Ok(())
    }

    /// Advance to the next preset and regenerate with the current seed.
    pub fn cycle_preset(&mut self) -> Result<(), String> {
        let next = self.preset.next();
        self.regenerate(next, self.seed)
    }

    /// Bump the seed by `delta` (wrapping non-negative) and regenerate.
    pub fn nudge_seed(&mut self, delta: i64) -> Result<(), String> {
        let seed = if delta >= 0 {
            self.seed.wrapping_add(delta as u64)
        } else {
            self.seed.wrapping_sub(delta.unsigned_abs())
        };
        let seed = seed.min(threetone::native_scene::MAX_JSON_SAFE_INTEGER);
        let next = self.preset;
        self.regenerate(next, seed)
    }

    /// Object count of the current scene.
    #[must_use]
    pub fn object_count(&self) -> usize {
        self.scene.as_ref().map_or(0, |scene| scene.objects.len())
    }

    /// Select previous/next object (wraps).
    pub fn select_step(&mut self, delta: i32) {
        let count = self.object_count();
        if count == 0 {
            self.selected = 0;
            return;
        }
        let current = self.selected % count;
        let next = if delta >= 0 {
            (current + delta as usize) % count
        } else {
            (current + count - (delta.unsigned_abs() as usize % count)) % count
        };
        self.selected = next;
    }

    /// Edit one kit parameter of the selected object. Validation is transactional:
    /// on failure the old scene is preserved and the error is returned.
    pub fn adjust_selected(&mut self, field: LocationParamField, value: f32) -> Result<(), String> {
        if !value.is_finite() {
            return Err("значение параметра не конечно".into());
        }
        let Some(scene) = self.scene.as_mut() else {
            return Err("локация не сгенерирована".into());
        };
        if scene.objects.is_empty() {
            return Err("в локации нет объектов".into());
        }
        let index = self.selected % scene.objects.len();
        let previous = scene.objects[index].params.clone();
        let params = &mut scene.objects[index].params;
        match field {
            LocationParamField::Scale => {
                params.scale = (value * 100.0).round() / 100.0;
            }
            LocationParamField::Moss => {
                params.moss = (value * 100.0).round() / 100.0;
            }
            LocationParamField::Glow => {
                params.glow = (value * 100.0).round() / 100.0;
            }
            LocationParamField::Variant => {
                let current = i32::from(params.variant);
                let next = (current + value.round() as i32).rem_euclid(256);
                params.variant = next as u8;
            }
        }
        if let Err(error) = params.validate().and_then(|()| {
            scene.validate().map_err(|error| {
                threetone::environment_kit::KitError::InvalidParams(error.to_string())
            })
        }) {
            scene.objects[index].params = previous;
            return Err(error.to_string());
        }
        self.revision = self.revision.wrapping_add(1).max(1);
        self.last_message = format!("параметр обновлён: {}", scene.objects[index].id);
        self.last_ok = true;
        Ok(())
    }

    /// Serialize the current scene to canonical OGON and write it to `path`.
    ///
    /// A `.json` target is rejected because JSON is an external format;
    /// validation and serialization run before any temporary file is created.
    pub fn save_to(&mut self, path: &Path) -> Result<(), String> {
        let Some(scene) = self.scene.as_ref() else {
            return Err("локация не сгенерирована".into());
        };
        if path.as_os_str().is_empty() {
            return Err("путь файла локации пуст".into());
        }
        if has_json_extension(path) {
            return Err(json_save_rejected(path));
        }
        scene
            .validate()
            .map_err(|error| format!("валидация native-сцены: {error}"))?;
        let text = scene
            .to_ogon_string()
            .map_err(|error| format!("сериализация OGON-сцены: {error}"))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!("не удалось создать папку '{}': {error}", parent.display())
                })?;
            }
        }
        let file_name = path
            .file_name()
            .ok_or_else(|| format!("некорректный путь файла локации '{}'", path.display()))?;
        let mut temp_name = std::ffi::OsString::from(".");
        temp_name.push(file_name);
        temp_name.push(format!(".{}.tmp", std::process::id()));
        let temp_path = path.with_file_name(temp_name);
        if let Err(error) = fs::write(&temp_path, text) {
            let _ = fs::remove_file(&temp_path);
            return Err(format!("не удалось записать '{}': {error}", path.display()));
        }
        if let Err(error) = fs::rename(&temp_path, path) {
            let _ = fs::remove_file(&temp_path);
            return Err(format!(
                "не удалось сохранить '{}' (атомарная замена): {error}",
                path.display()
            ));
        }
        self.path = path.to_path_buf();
        self.last_message = format!("сохранено: {}", path.display());
        self.last_ok = true;
        Ok(())
    }

    /// Read, validate and apply an OGON native scene file transactionally.
    ///
    /// `.json` files and JSON content are rejected with a clear Russian error
    /// hinting at external CLI conversion (`convert-scene`); the previous scene,
    /// selection, path and revision are preserved on any failure.
    pub fn load_from(&mut self, path: &Path) -> Result<(), String> {
        if path.as_os_str().is_empty() {
            return Err("путь файла локации пуст".into());
        }
        let text = fs::read_to_string(path)
            .map_err(|error| format!("не удалось прочитать '{}': {error}", path.display()))?;
        if has_json_extension(path) || starts_with_json_header(&text) {
            return Err(json_not_internal(path));
        }
        let scene = NativeScene::from_ogon_str(&text)
            .map_err(|error| format!("загрузка OGON-сцены: {error}"))?;
        let name = scene.name.clone();
        let count = scene.objects.len();
        self.scene = Some(scene);
        self.selected = 0;
        self.revision = self.revision.wrapping_add(1).max(1);
        self.path = path.to_path_buf();
        self.last_message = format!("загружено '{name}' ({count} объектов)");
        self.last_ok = true;
        Ok(())
    }
}

fn has_json_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

fn starts_with_json_header(text: &str) -> bool {
    let trimmed = text.trim_start_matches(|ch: char| ch.is_whitespace() || ch == '\u{feff}');
    trimmed.starts_with('{') || trimmed.starts_with('[')
}

fn json_not_internal(path: &Path) -> String {
    format!(
        "JSON не является внутренним форматом локации: '{}'. Локация хранится только в OGON (.ogon / #!ogon); сконвертируйте JSON в OGON через CLI (convert-scene) вне редактора",
        path.display()
    )
}

fn json_save_rejected(path: &Path) -> String {
    format!(
        "нельзя сохранить локацию в JSON-файл '{}': JSON — внешний формат, а не внутренний. Сохраняйте локацию в OGON (.ogon); сконвертировать в JSON можно только вне редактора через CLI (convert-scene)",
        path.display()
    )
}

fn build_scene(preset: LocationPreset, seed: u64) -> Result<NativeScene, String> {
    let mut scene = courtyard_u_prohoda(seed).map_err(|error| error.to_string())?;
    if preset != LocationPreset::Courtyard {
        scene
            .objects
            .retain(|object| preset.includes_family(object.module.family()));
        let retained: std::collections::BTreeSet<String> = scene
            .objects
            .iter()
            .map(|object| object.id.clone())
            .collect();
        scene
            .dynamics
            .retain(|dynamic| retained.contains(&dynamic.object_id));
        scene.lights.clear();
        scene.particles.clear();
        let label = preset.label_ru();
        let suffix = " (пресет)";
        let mut name = label.to_string();
        name.push_str(suffix);
        if name.chars().count() > MAX_SCENE_NAME_CHARS {
            name.truncate(MAX_SCENE_NAME_CHARS);
        }
        scene.name = name;
        scene
            .validate()
            .map_err(|error| format!("пресет '{}': {error}", preset.label_ru()))?;
    }
    Ok(scene)
}

#[cfg(test)]
mod tests {
    use super::*;
    use threetone::environment_kit::{MAX_PARAMS_GLOW, MAX_PARAMS_SCALE, MIN_PARAMS_SCALE};

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join("opencode").join(format!(
            "3tone_editor_location_{}_{}.ogon",
            std::process::id(),
            name
        ))
    }

    #[test]
    fn presets_generate_valid_scenes_and_filter_families() {
        let mut state = LocationState::new(temp_path("preset"));
        assert!(state.scene.is_some());
        assert!(state.object_count() >= 100);
        for preset in LocationPreset::ALL {
            state.regenerate(preset, 42).unwrap();
            let scene = state.scene.as_ref().unwrap();
            assert!(!scene.objects.is_empty());
            assert!(scene.terrain.is_some());
            assert!(scene.sky.is_some());
            assert!(scene.lighting.is_some());
            assert!(!scene.waters.is_empty());
            if preset != LocationPreset::Courtyard {
                let ids: std::collections::BTreeSet<&str> = scene
                    .objects
                    .iter()
                    .map(|object| object.id.as_str())
                    .collect();
                for object in &scene.objects {
                    assert!(preset.includes_family(object.module.family()));
                }
                for dynamic in &scene.dynamics {
                    assert!(ids.contains(dynamic.object_id.as_str()));
                }
            } else {
                assert!(scene.dynamics.len() >= 8);
                assert!(!scene.particles.is_empty());
            }
        }
        assert!(state.cycle_preset().is_ok());
        assert_eq!(state.seed, 42);
        let before = state.revision;
        assert!(state.nudge_seed(5).is_ok());
        assert_eq!(state.seed, 47);
        assert!(state.revision > before);
        assert!(LocationPreset::Courtyard.next() == LocationPreset::Arden);
    }

    #[test]
    fn save_load_round_trip_and_transactional_failures() {
        let mut state = LocationState::new(temp_path("initial"));
        state.regenerate(LocationPreset::Courtyard, 77).unwrap();
        let path = temp_path("saved");
        state.save_to(&path).unwrap();
        let original = state.scene.clone().unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("#!ogon version 1.0\n"));
        assert!(text.contains("#!format \"3tone.native_scene.ogon\""));
        assert!(text.contains("Двор у Прохода"));

        let mut loaded = LocationState::new(temp_path("loaded"));
        loaded.load_from(&path).unwrap();
        assert_eq!(loaded.scene.as_ref().unwrap(), &original);

        // Corrupt file rejected without mutating the previous scene.
        let bad_path = temp_path("bad");
        fs::write(&bad_path, "{broken").unwrap();
        let before_scene = loaded.scene.clone();
        let before_path = loaded.path.clone();
        let before_revision = loaded.revision;
        assert!(loaded.load_from(&bad_path).is_err());
        assert_eq!(loaded.scene, before_scene);
        assert_eq!(loaded.path, before_path);
        assert_eq!(loaded.revision, before_revision);

        // Wrong version rejected transactionally.
        let wrong_version = text.replacen("#!ogon version 1.0", "#!ogon version 9.0", 1);
        assert_ne!(wrong_version, text);
        fs::write(&bad_path, wrong_version).unwrap();
        assert!(loaded.load_from(&bad_path).is_err());
        assert_eq!(loaded.scene, before_scene);
        assert_eq!(loaded.path, before_path);

        // JSON files and JSON content inside `.ogon` are rejected clearly.
        let json_path = temp_path("json").with_extension("json");
        fs::write(&json_path, "{\"format\":\"3tone.native_scene\"}").unwrap();
        let error = loaded.load_from(&json_path).unwrap_err();
        assert!(error.contains("JSON"), "unexpected error: {error}");
        assert!(error.contains("convert-scene"), "unexpected error: {error}");
        assert_eq!(loaded.scene, before_scene);
        assert_eq!(loaded.path, before_path);
        let json_in_ogon = temp_path("json_in_ogon");
        fs::write(&json_in_ogon, "{\"format\":\"3tone.native_scene\"}").unwrap();
        let error = loaded.load_from(&json_in_ogon).unwrap_err();
        assert!(error.contains("JSON"), "unexpected error: {error}");
        assert!(error.contains("convert-scene"), "unexpected error: {error}");
        assert_eq!(loaded.scene, before_scene);

        // Saving to a `.json` path is rejected and leaves the file untouched.
        fs::write(&json_path, "keep-existing").unwrap();
        let error = state.save_to(&json_path).unwrap_err();
        assert!(error.contains("JSON"), "unexpected error: {error}");
        assert!(error.contains("convert-scene"), "unexpected error: {error}");
        assert_eq!(fs::read_to_string(&json_path).unwrap(), "keep-existing");
        assert_eq!(state.path, path);

        // Missing file rejected without mutating state.
        let _ = fs::remove_file(&path);
        let before_scene = state.scene.clone();
        assert!(state.load_from(&path).is_err());
        assert_eq!(state.scene, before_scene);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&bad_path);
        let _ = fs::remove_file(&json_path);
        let _ = fs::remove_file(&json_in_ogon);
    }

    #[test]
    fn selection_and_param_editing_are_bounded_and_transactional() {
        let mut state = LocationState::new(temp_path("params"));
        state.regenerate(LocationPreset::Courtyard, 5).unwrap();
        let count = state.object_count();
        state.select_step(1);
        assert_eq!(state.selected, 1);
        state.select_step(-1);
        assert_eq!(state.selected, 0);
        state.select_step(-1);
        assert_eq!(state.selected, count - 1);
        state.selected = 0;
        let id = state.selected_object().unwrap().id.clone();
        state
            .adjust_selected(LocationParamField::Scale, 1.25)
            .unwrap();
        assert!((state.selected_object().unwrap().params.scale - 1.25).abs() < 1e-6);
        state
            .adjust_selected(LocationParamField::Moss, 0.7)
            .unwrap();
        state
            .adjust_selected(LocationParamField::Glow, 1.5)
            .unwrap();
        let variant_before = state.selected_object().unwrap().params.variant;
        state
            .adjust_selected(LocationParamField::Variant, 1.0)
            .unwrap();
        assert_eq!(
            state.selected_object().unwrap().params.variant,
            variant_before.wrapping_add(1)
        );
        // Invalid scale rejected and previous value preserved.
        let before_revision = state.revision;
        assert!(state
            .adjust_selected(LocationParamField::Scale, MAX_PARAMS_SCALE + 1.0)
            .is_err());
        assert!(state
            .adjust_selected(LocationParamField::Scale, MIN_PARAMS_SCALE - 1.0)
            .is_err());
        assert!(state
            .adjust_selected(LocationParamField::Glow, MAX_PARAMS_GLOW + 1.0)
            .is_err());
        assert!((state.selected_object().unwrap().params.scale - 1.25).abs() < 1e-6);
        assert_eq!(state.revision, before_revision);
        assert!(state
            .adjust_selected(LocationParamField::Moss, f32::NAN)
            .is_err());
        assert_eq!(state.selected_object().unwrap().id, id);
        state.toggle_active();
        assert!(state.active);
        state.toggle_active();
        assert!(!state.active);
    }
}
