use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use threetone::material::{MaterialDesc, MaterialValue, PbrMaterialParams, MAX_NAME_LEN};

use crate::model::EditorModel;

pub const MATERIALS_DIR_NAME: &str = "materials";
pub const MATERIAL_FILE_SUFFIX: &str = ".material.ogon";
pub const MAX_MATERIALS: usize = 256;
pub const MAX_LISTED_FILES: usize = 512;
pub const MAX_STATUS_CHARS: usize = 512;
pub const MAX_EDIT_CHARS: usize = 96;
static MATERIAL_SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Which text field is currently being edited in the Materials panel.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaterialEditField {
    Name,
    AlbedoR,
    AlbedoG,
    AlbedoB,
    AlbedoA,
    Metallic,
    Roughness,
    EmissiveR,
    EmissiveG,
    EmissiveB,
    TextureSampler(usize),
    TextureSlot(usize),
    NewParamName,
    NewParamValue,
}

/// One editable material entry in the editor library.
#[derive(Clone, Debug, PartialEq)]
pub struct EditableMaterial {
    pub desc: MaterialDesc,
    pub pbr: PbrMaterialParams,
    /// Project-relative or absolute path used for save/load. `None` means unsaved draft.
    pub path: Option<PathBuf>,
    pub dirty: bool,
}

impl EditableMaterial {
    pub fn new_default(name: &str) -> Result<Self, String> {
        let mut desc = MaterialDesc::new(name).map_err(|e| e.to_string())?;
        let pbr = PbrMaterialParams::default();
        pbr.apply_to(&mut desc).map_err(|e| e.to_string())?;
        Ok(Self {
            desc,
            pbr,
            path: None,
            dirty: true,
        })
    }

    pub fn from_desc(desc: MaterialDesc, path: Option<PathBuf>) -> Result<Self, String> {
        let pbr = PbrMaterialParams::from_material_desc(&desc).map_err(|e| e.to_string())?;
        Ok(Self {
            desc,
            pbr,
            path,
            dirty: false,
        })
    }
}

#[derive(Clone, Debug)]
pub struct MaterialsState {
    pub materials: Vec<EditableMaterial>,
    pub selected: Option<usize>,
    pub selected_texture: usize,
    pub selected_param: usize,
    pub status: String,
    pub last_error: Option<String>,
    pub files: Vec<PathBuf>,
    pub selected_file: Option<usize>,
    pub file_scroll: usize,
    pub edit_field: Option<MaterialEditField>,
    pub edit_buffer: String,
    /// Buffer for adding a new parameter (name/value pair).
    pub new_param_name: String,
    pub new_param_value: String,
    pub new_param_kind: MaterialParamKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaterialParamKind {
    Float,
    Int,
    Bool,
}

impl MaterialParamKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Int => "int",
            Self::Bool => "bool",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Float => Self::Int,
            Self::Int => Self::Bool,
            Self::Bool => Self::Float,
        }
    }
}

impl MaterialsState {
    #[must_use]
    pub fn new(project_dir: &Path) -> Self {
        let mut state = Self {
            materials: Vec::new(),
            selected: None,
            selected_texture: 0,
            selected_param: 0,
            status: String::new(),
            last_error: None,
            files: Vec::new(),
            selected_file: None,
            file_scroll: 0,
            edit_field: None,
            edit_buffer: String::new(),
            new_param_name: "u_custom".to_owned(),
            new_param_value: "0.0".to_owned(),
            new_param_kind: MaterialParamKind::Float,
        };
        // Default library entry so the panel is immediately useful.
        if let Ok(mat) = EditableMaterial::new_default("default_material") {
            state.materials.push(mat);
            state.selected = Some(0);
        }
        state.refresh_files(project_dir);
        state
    }

    pub fn reset_for_project(&mut self, project_dir: &Path) {
        *self = Self::new(project_dir);
    }

    #[must_use]
    pub fn materials_dir(project_dir: &Path) -> PathBuf {
        project_dir.join("assets").join(MATERIALS_DIR_NAME)
    }

    #[cfg(test)]
    pub fn selected_material(&self) -> Option<&EditableMaterial> {
        let idx = self.selected?;
        self.materials.get(idx)
    }

    pub fn set_status(&mut self, ok: bool, message: impl Into<String>) {
        let mut msg = message.into();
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

    pub fn clamp_selection(&mut self) {
        if self.materials.is_empty() {
            self.selected = None;
            self.selected_texture = 0;
            self.selected_param = 0;
            return;
        }
        let max = self.materials.len().saturating_sub(1);
        let sel = self.selected.unwrap_or(0).min(max);
        self.selected = Some(sel);
        if let Some(mat) = self.materials.get(sel) {
            let tex_len = mat.desc.textures().len();
            if tex_len == 0 {
                self.selected_texture = 0;
            } else if self.selected_texture >= tex_len {
                self.selected_texture = tex_len - 1;
            }
            let param_len = extra_params(mat).len();
            if param_len == 0 {
                self.selected_param = 0;
            } else if self.selected_param >= param_len {
                self.selected_param = param_len - 1;
            }
        }
    }

    pub fn refresh_files(&mut self, project_dir: &Path) {
        let dir = Self::materials_dir(project_dir);
        let mut files: Vec<PathBuf> = Vec::new();
        if let Ok(read_dir) = fs::read_dir(&dir) {
            for entry in read_dir.flatten() {
                let path = entry.path();
                if !path.is_file() {
                    continue;
                }
                if path.file_name().and_then(|n| n.to_str()).is_none() {
                    continue;
                }
                let is_ogon = path
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("ogon"));
                if is_ogon {
                    files.push(path);
                }
            }
        }
        files.sort_by(|a, b| {
            let an = a.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let bn = b.file_name().and_then(|n| n.to_str()).unwrap_or("");
            an.to_ascii_lowercase()
                .cmp(&bn.to_ascii_lowercase())
                .then_with(|| an.cmp(bn))
                .then_with(|| a.cmp(b))
        });
        if files.len() > MAX_LISTED_FILES {
            files.truncate(MAX_LISTED_FILES);
        }
        self.files = files;
        if self.files.is_empty() {
            self.selected_file = None;
        } else if let Some(sel) = self.selected_file {
            if sel >= self.files.len() {
                self.selected_file = Some(self.files.len() - 1);
            }
        }
        if self.file_scroll >= self.files.len() {
            self.file_scroll = self.files.len().saturating_sub(1);
        }
    }

    pub fn select(&mut self, index: usize) {
        if index < self.materials.len() {
            self.selected = Some(index);
            self.selected_texture = 0;
            self.selected_param = 0;
            self.edit_field = None;
            self.edit_buffer.clear();
        }
    }

    pub fn select_file(&mut self, index: usize) {
        if index < self.files.len() {
            self.selected_file = Some(index);
        }
    }

    pub fn new_material(&mut self) -> Result<(), String> {
        if self.materials.len() >= MAX_MATERIALS {
            return Err(format!("material limit reached ({MAX_MATERIALS})"));
        }
        let name = next_material_name(&self.materials, "material");
        let mat = EditableMaterial::new_default(&name)?;
        self.materials.push(mat);
        self.selected = Some(self.materials.len() - 1);
        self.selected_texture = 0;
        self.selected_param = 0;
        self.set_status(true, format!("Created material '{name}'"));
        Ok(())
    }

    pub fn duplicate_selected(&mut self) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        if self.materials.len() >= MAX_MATERIALS {
            return Err(format!("material limit reached ({MAX_MATERIALS})"));
        }
        let Some(source) = self.materials.get(idx).cloned() else {
            return Err("no material selected".to_owned());
        };
        let base = format!("{}_copy", source.desc.name());
        let name = next_material_name(&self.materials, &base);
        let mut desc = source.desc.clone();
        // Rebuild desc with validated new name by serializing fields into a fresh MaterialDesc.
        let mut cloned = MaterialDesc::new(&name).map_err(|e| e.to_string())?;
        for (k, v) in desc.parameters() {
            cloned.set_value(k.clone(), *v).map_err(|e| e.to_string())?;
        }
        for (k, v) in desc.textures() {
            cloned
                .set_texture(k.clone(), v.clone())
                .map_err(|e| e.to_string())?;
        }
        // keep desc as cloned
        desc = cloned;
        let pbr = PbrMaterialParams::from_material_desc(&desc).map_err(|e| e.to_string())?;
        self.materials.push(EditableMaterial {
            desc,
            pbr,
            path: None,
            dirty: true,
        });
        self.selected = Some(self.materials.len() - 1);
        self.selected_texture = 0;
        self.selected_param = 0;
        self.set_status(true, format!("Duplicated material as '{name}'"));
        Ok(())
    }

    pub fn delete_selected(&mut self) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        if idx >= self.materials.len() {
            return Err("no material selected".to_owned());
        }
        let removed = self.materials.remove(idx);
        if self.materials.is_empty() {
            self.selected = None;
        } else {
            let next = idx.min(self.materials.len() - 1);
            self.selected = Some(next);
        }
        self.clamp_selection();
        self.set_status(true, format!("Deleted material '{}'", removed.desc.name()));
        Ok(())
    }

    pub fn rename_selected(&mut self, new_name: &str) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let name = new_name.trim();
        validate_material_name(name)?;
        if let Some((other_idx, _)) = self
            .materials
            .iter()
            .enumerate()
            .find(|(i, m)| *i != idx && m.desc.name() == name)
        {
            let _ = other_idx;
            return Err(format!("material name '{name}' is already used"));
        }
        let Some(current) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        // Rebuild MaterialDesc with new name, preserving params/textures.
        let mut rebuilt = MaterialDesc::new(name).map_err(|e| e.to_string())?;
        for (k, v) in current.desc.parameters() {
            rebuilt
                .set_value(k.clone(), *v)
                .map_err(|e| e.to_string())?;
        }
        for (k, v) in current.desc.textures() {
            rebuilt
                .set_texture(k.clone(), v.clone())
                .map_err(|e| e.to_string())?;
        }
        let Some(slot) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        slot.desc = rebuilt;
        slot.dirty = true;
        self.set_status(true, format!("Renamed material to '{name}'"));
        Ok(())
    }

    pub fn begin_edit(&mut self, field: MaterialEditField, initial: String) {
        let mut buf = initial;
        if buf.len() > MAX_EDIT_CHARS {
            buf.truncate(MAX_EDIT_CHARS);
        }
        self.edit_field = Some(field);
        self.edit_buffer = buf;
    }

    pub fn cancel_edit(&mut self) {
        self.edit_field = None;
        self.edit_buffer.clear();
    }

    pub fn apply_edit(&mut self) -> Result<(), String> {
        let Some(field) = self.edit_field.clone() else {
            return Err("no active edit field".to_owned());
        };
        let value = self.edit_buffer.trim().to_owned();
        let result = match field {
            MaterialEditField::Name => self.rename_selected(&value),
            MaterialEditField::AlbedoR => self.set_pbr_component(PbrComponent::AlbedoR, &value),
            MaterialEditField::AlbedoG => self.set_pbr_component(PbrComponent::AlbedoG, &value),
            MaterialEditField::AlbedoB => self.set_pbr_component(PbrComponent::AlbedoB, &value),
            MaterialEditField::AlbedoA => self.set_pbr_component(PbrComponent::AlbedoA, &value),
            MaterialEditField::Metallic => self.set_pbr_component(PbrComponent::Metallic, &value),
            MaterialEditField::Roughness => self.set_pbr_component(PbrComponent::Roughness, &value),
            MaterialEditField::EmissiveR => self.set_pbr_component(PbrComponent::EmissiveR, &value),
            MaterialEditField::EmissiveG => self.set_pbr_component(PbrComponent::EmissiveG, &value),
            MaterialEditField::EmissiveB => self.set_pbr_component(PbrComponent::EmissiveB, &value),
            MaterialEditField::TextureSampler(index) => self.set_texture_sampler(index, &value),
            MaterialEditField::TextureSlot(index) => self.set_texture_slot(index, &value),
            MaterialEditField::NewParamName => {
                self.new_param_name = value;
                Ok(())
            }
            MaterialEditField::NewParamValue => {
                self.new_param_value = value;
                Ok(())
            }
        };
        if result.is_ok() {
            self.edit_field = None;
            self.edit_buffer.clear();
        }
        result
    }

    pub fn set_pbr_component(&mut self, component: PbrComponent, text: &str) -> Result<(), String> {
        let parsed = parse_f32_strict(text)?;
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let Some(mat) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        let mut next_pbr = mat.pbr;
        match component {
            PbrComponent::AlbedoR => next_pbr.base_color[0] = parsed,
            PbrComponent::AlbedoG => next_pbr.base_color[1] = parsed,
            PbrComponent::AlbedoB => next_pbr.base_color[2] = parsed,
            PbrComponent::AlbedoA => next_pbr.base_color[3] = parsed,
            PbrComponent::Metallic => next_pbr.metallic = parsed,
            PbrComponent::Roughness => next_pbr.roughness = parsed,
            PbrComponent::EmissiveR => next_pbr.emissive[0] = parsed,
            PbrComponent::EmissiveG => next_pbr.emissive[1] = parsed,
            PbrComponent::EmissiveB => next_pbr.emissive[2] = parsed,
        }
        next_pbr.validate().map_err(|e| e.to_string())?;
        let Some(mat) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        // apply atomically: clone desc, apply, then commit
        let mut next_desc = mat.desc.clone();
        next_pbr
            .apply_to(&mut next_desc)
            .map_err(|e| e.to_string())?;
        mat.pbr = next_pbr;
        mat.desc = next_desc;
        mat.dirty = true;
        self.set_status(true, "PBR parameter updated");
        Ok(())
    }

    pub fn nudge_pbr(&mut self, component: PbrComponent, delta: f32) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let Some(mat) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        let current = match component {
            PbrComponent::AlbedoR => mat.pbr.base_color[0],
            PbrComponent::AlbedoG => mat.pbr.base_color[1],
            PbrComponent::AlbedoB => mat.pbr.base_color[2],
            PbrComponent::AlbedoA => mat.pbr.base_color[3],
            PbrComponent::Metallic => mat.pbr.metallic,
            PbrComponent::Roughness => mat.pbr.roughness,
            PbrComponent::EmissiveR => mat.pbr.emissive[0],
            PbrComponent::EmissiveG => mat.pbr.emissive[1],
            PbrComponent::EmissiveB => mat.pbr.emissive[2],
        };
        let next = (current + delta).clamp(component.min(), component.max());
        let text = format!("{next:.3}");
        self.set_pbr_component(component, &text)
    }

    pub fn add_texture_slot(&mut self) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let Some(mat) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        let name = next_sampler_name(mat.desc.textures().keys().map(String::as_str));
        let mut next_desc = mat.desc.clone();
        next_desc
            .set_texture(name.clone(), "default".to_owned())
            .map_err(|e| e.to_string())?;
        let Some(mat) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        mat.desc = next_desc;
        mat.dirty = true;
        let tex_len = mat.desc.textures().len();
        if tex_len > 0 {
            self.selected_texture = tex_len - 1;
        }
        self.set_status(true, format!("Added texture slot '{name}'"));
        Ok(())
    }

    pub fn remove_selected_texture(&mut self) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let Some(mat) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        let keys: Vec<String> = mat.desc.textures().keys().cloned().collect();
        if keys.is_empty() {
            return Err("no texture slot selected".to_owned());
        }
        let tex_index = self.selected_texture.min(keys.len() - 1);
        let Some(key) = keys.get(tex_index).cloned() else {
            return Err("no texture slot selected".to_owned());
        };
        let mut next_desc = mat.desc.clone();
        next_desc.remove_texture(&key);
        let Some(mat) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        mat.desc = next_desc;
        mat.dirty = true;
        self.clamp_selection();
        self.set_status(true, format!("Removed texture slot '{key}'"));
        Ok(())
    }

    pub fn set_texture_sampler(
        &mut self,
        texture_index: usize,
        new_sampler: &str,
    ) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let Some(mat) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        let entries: Vec<(String, String)> = mat
            .desc
            .textures()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if texture_index >= entries.len() {
            return Err("no texture slot selected".to_owned());
        }
        let Some((old_key, old_value)) = entries.get(texture_index).cloned() else {
            return Err("no texture slot selected".to_owned());
        };
        let sampler = new_sampler.trim();
        if sampler == old_key {
            return Ok(());
        }
        if entries
            .iter()
            .enumerate()
            .any(|(i, (k, _))| i != texture_index && k == sampler)
        {
            return Err(format!("texture sampler '{sampler}' already exists"));
        }
        // Rebuild textures preserving order except renamed key, keeping deterministic BTreeMap semantics.
        let mut next_desc = MaterialDesc::new(mat.desc.name()).map_err(|e| e.to_string())?;
        for (k, v) in mat.desc.parameters() {
            next_desc
                .set_value(k.clone(), *v)
                .map_err(|e| e.to_string())?;
        }
        for (i, (k, v)) in entries.iter().enumerate() {
            let key = if i == texture_index {
                sampler
            } else {
                k.as_str()
            };
            let val = if i == texture_index {
                old_value.as_str()
            } else {
                v.as_str()
            };
            next_desc
                .set_texture(key.to_owned(), val.to_owned())
                .map_err(|e| e.to_string())?;
        }
        let Some(mat) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        mat.desc = next_desc;
        mat.dirty = true;
        self.set_status(true, format!("Renamed texture sampler to '{sampler}'"));
        Ok(())
    }

    pub fn set_texture_slot(&mut self, texture_index: usize, new_slot: &str) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let Some(mat) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        let entries: Vec<(String, String)> = mat
            .desc
            .textures()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let Some((sampler, _)) = entries.get(texture_index).cloned() else {
            return Err("no texture slot selected".to_owned());
        };
        let slot = new_slot.trim();
        let mut next_desc = mat.desc.clone();
        next_desc
            .set_texture(sampler.clone(), slot.to_owned())
            .map_err(|e| e.to_string())?;
        let Some(mat) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        mat.desc = next_desc;
        mat.dirty = true;
        self.set_status(true, format!("Updated texture '{sampler}'"));
        Ok(())
    }

    pub fn add_custom_param(&mut self) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let name = self.new_param_name.trim().to_owned();
        if name.is_empty() {
            return Err("parameter name is empty".to_owned());
        }
        let value = parse_param_value(self.new_param_kind, self.new_param_value.trim())?;
        let Some(mat) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        let mut next_desc = mat.desc.clone();
        next_desc
            .set_value(name.clone(), value)
            .map_err(|e| e.to_string())?;
        mat.desc = next_desc;
        mat.dirty = true;
        self.set_status(true, format!("Set parameter '{name}'"));
        Ok(())
    }

    pub fn remove_selected_param(&mut self) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let Some(mat) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        let params = extra_params(mat);
        if params.is_empty() {
            return Err("no parameter selected".to_owned());
        }
        let pidx = self.selected_param.min(params.len() - 1);
        let Some((name, _)) = params.get(pidx).cloned() else {
            return Err("no parameter selected".to_owned());
        };
        let mut next_desc = mat.desc.clone();
        next_desc.remove_value(&name);
        let pbr = PbrMaterialParams::from_material_desc(&next_desc).map_err(|e| e.to_string())?;
        let Some(mat) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        mat.desc = next_desc;
        mat.pbr = pbr;
        mat.dirty = true;
        self.clamp_selection();
        self.set_status(true, format!("Removed parameter '{name}'"));
        Ok(())
    }

    pub fn validate_selected(&mut self) -> Result<(), String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let Some(mat) = self.materials.get(idx) else {
            return Err("no material selected".to_owned());
        };
        mat.desc.validate().map_err(|e| e.to_string())?;
        mat.pbr.validate().map_err(|e| e.to_string())?;
        let name = mat.desc.name().to_owned();
        self.set_status(true, format!("Material '{name}' is valid"));
        Ok(())
    }

    pub fn save_selected(&mut self, project_dir: &Path) -> Result<PathBuf, String> {
        let Some(idx) = self.selected else {
            return Err("no material selected".to_owned());
        };
        let (name, path_hint, desc) = {
            let Some(mat) = self.materials.get(idx) else {
                return Err("no material selected".to_owned());
            };
            (
                mat.desc.name().to_owned(),
                mat.path.clone(),
                mat.desc.clone(),
            )
        };
        let dir = Self::materials_dir(project_dir);
        fs::create_dir_all(&dir)
            .map_err(|e| format!("failed to create materials dir '{}': {e}", dir.display()))?;
        let path = path_hint.unwrap_or_else(|| dir.join(format!("{name}{MATERIAL_FILE_SUFFIX}")));
        // Validate before serialization.
        desc.validate().map_err(|e| e.to_string())?;
        let text = desc.to_ogon_string().map_err(|e| e.to_string())?;
        write_atomic(&path, &text)?;
        let Some(mat) = self.materials.get_mut(idx) else {
            return Err("no material selected".to_owned());
        };
        mat.path = Some(path.clone());
        mat.dirty = false;
        self.refresh_files(project_dir);
        self.set_status(true, format!("Saved material to '{}'", path.display()));
        Ok(path)
    }

    pub fn load_selected_file(&mut self, project_dir: &Path) -> Result<(), String> {
        let Some(file_idx) = self.selected_file else {
            return Err("no material file selected".to_owned());
        };
        let Some(path) = self.files.get(file_idx).cloned() else {
            return Err("no material file selected".to_owned());
        };
        self.load_path(&path)?;
        self.refresh_files(project_dir);
        Ok(())
    }

    pub fn load_path(&mut self, path: &Path) -> Result<(), String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        // Strict: reject JSON/empty/broken via MaterialDesc parser.
        let desc = MaterialDesc::from_ogon_str(&text).map_err(|e| e.to_string())?;
        let material = EditableMaterial::from_desc(desc, Some(path.to_path_buf()))?;
        let name = material.desc.name().to_owned();
        // Replace existing material with same name, else insert.
        if let Some(existing) = self.materials.iter().position(|m| m.desc.name() == name) {
            self.materials[existing] = material;
            self.selected = Some(existing);
        } else {
            if self.materials.len() >= MAX_MATERIALS {
                return Err(format!("material limit reached ({MAX_MATERIALS})"));
            }
            self.materials.push(material);
            self.selected = Some(self.materials.len() - 1);
        }
        self.selected_texture = 0;
        self.selected_param = 0;
        self.edit_field = None;
        self.edit_buffer.clear();
        self.clamp_selection();
        self.set_status(true, format!("Loaded material '{name}'"));
        Ok(())
    }

    pub fn select_texture(&mut self, index: usize) {
        self.selected_texture = index;
        self.clamp_selection();
    }

    pub fn select_param(&mut self, index: usize) {
        self.selected_param = index;
        self.clamp_selection();
    }

    pub fn cycle_new_param_kind(&mut self) {
        self.new_param_kind = self.new_param_kind.next();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PbrComponent {
    AlbedoR,
    AlbedoG,
    AlbedoB,
    AlbedoA,
    Metallic,
    Roughness,
    EmissiveR,
    EmissiveG,
    EmissiveB,
}

impl PbrComponent {
    #[must_use]
    pub const fn min(self) -> f32 {
        match self {
            Self::Roughness => 0.04,
            _ => 0.0,
        }
    }

    #[must_use]
    pub const fn max(self) -> f32 {
        match self {
            Self::EmissiveR | Self::EmissiveG | Self::EmissiveB => 100.0,
            _ => 1.0,
        }
    }
}

fn parse_f32_strict(text: &str) -> Result<f32, String> {
    let value: f32 = text
        .trim()
        .parse()
        .map_err(|_| format!("invalid number '{text}'"))?;
    if !value.is_finite() {
        return Err("value must be finite".to_owned());
    }
    Ok(value)
}

fn parse_param_value(kind: MaterialParamKind, text: &str) -> Result<MaterialValue, String> {
    match kind {
        MaterialParamKind::Float => {
            let v = parse_f32_strict(text)?;
            MaterialValue::float(v).map_err(|e| e.to_string())
        }
        MaterialParamKind::Int => {
            let v: i32 = text
                .trim()
                .parse()
                .map_err(|_| format!("invalid integer '{text}'"))?;
            Ok(MaterialValue::Int(v))
        }
        MaterialParamKind::Bool => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(MaterialValue::Bool(true)),
            "false" | "0" | "no" | "off" => Ok(MaterialValue::Bool(false)),
            _ => Err(format!("invalid bool '{text}'")),
        },
    }
}

fn validate_material_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("material name is empty".to_owned());
    }
    if name.len() > MAX_NAME_LEN {
        return Err(format!(
            "material name is too long (max {MAX_NAME_LEN} bytes)"
        ));
    }
    let ok = name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'));
    if !ok {
        return Err("material name must use ASCII letters, digits, '_', '.', '-'".to_owned());
    }
    Ok(())
}

fn next_material_name(existing: &[EditableMaterial], base: &str) -> String {
    let sanitized = sanitize_name_base(base);
    let candidate = sanitized.clone();
    if !existing.iter().any(|m| m.desc.name() == candidate) {
        return candidate;
    }
    for i in 2..=9999u32 {
        let name = format!("{sanitized}_{i}");
        if !existing.iter().any(|m| m.desc.name() == name) {
            return name;
        }
    }
    format!("{sanitized}_max")
}

fn sanitize_name_base(base: &str) -> String {
    let mut out = String::new();
    for ch in base.chars() {
        let c = if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' || ch == '-' {
            ch
        } else {
            '_'
        };
        out.push(c);
        if out.len() >= 48 {
            break;
        }
    }
    let trimmed = out.trim_matches('_').to_owned();
    let name = if trimmed.is_empty() {
        "material".to_owned()
    } else {
        trimmed
    };
    if name
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
    {
        name
    } else {
        format!("m_{name}")
    }
}

fn next_sampler_name<'a>(existing: impl Iterator<Item = &'a str>) -> String {
    let set: std::collections::BTreeSet<String> = existing.map(str::to_owned).collect();
    for i in 1..=9999u32 {
        let name = if i == 1 {
            "u_texture".to_owned()
        } else {
            format!("u_texture_{i}")
        };
        if !set.contains(&name) {
            return name;
        }
    }
    "u_texture_max".to_owned()
}

fn temp_sibling_path(path: &Path, counter: u64) -> Result<PathBuf, String> {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("invalid material file name: '{}'", path.display()))?;
    Ok(path.with_file_name(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        counter
    )))
}

pub fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("invalid material path: '{}'", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
    let counter = MATERIAL_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp = temp_sibling_path(path, counter)?;
    fs::write(&temp, text)
        .map_err(|e| format!("failed to write temp '{}': {e}", temp.display()))?;
    if let Err(err) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "failed to atomically replace material file '{}': {err}",
            path.display()
        ));
    }
    Ok(())
}

#[must_use]
pub fn extra_params(mat: &EditableMaterial) -> Vec<(String, MaterialValue)> {
    mat.desc
        .parameters()
        .iter()
        .filter(|(name, _)| !is_pbr_param(name))
        .map(|(name, value)| (name.clone(), *value))
        .collect()
}

#[must_use]
pub fn is_pbr_param(name: &str) -> bool {
    matches!(
        name,
        "u_albedo" | "u_metallic" | "u_roughness" | "u_emissive"
    )
}

#[must_use]
pub fn format_material_value(value: &MaterialValue) -> String {
    match value {
        MaterialValue::Float(v) => format!("{v:.4}"),
        MaterialValue::Vec2(v) => format!("[{:.3}, {:.3}]", v[0], v[1]),
        MaterialValue::Vec3(v) => format!("[{:.3}, {:.3}, {:.3}]", v[0], v[1], v[2]),
        MaterialValue::Vec4(v) => format!("[{:.3}, {:.3}, {:.3}, {:.3}]", v[0], v[1], v[2], v[3]),
        MaterialValue::Int(v) => v.to_string(),
        MaterialValue::Bool(v) => v.to_string(),
        MaterialValue::Mat3(_) => "mat3".to_owned(),
        MaterialValue::Mat4(_) => "mat4".to_owned(),
    }
}

// --- EditorModel actions (called from UI) ---

pub fn materials_new(model: &mut EditorModel) {
    match model.materials.new_material() {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_duplicate(model: &mut EditorModel) {
    match model.materials.duplicate_selected() {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_delete(model: &mut EditorModel) {
    match model.materials.delete_selected() {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_validate(model: &mut EditorModel) {
    match model.materials.validate_selected() {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_save(model: &mut EditorModel) {
    let dir = model.project_dir.clone();
    match model.materials.save_selected(&dir) {
        Ok(_) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_load(model: &mut EditorModel) {
    let dir = model.project_dir.clone();
    match model.materials.load_selected_file(&dir) {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_refresh_files(model: &mut EditorModel) {
    let dir = model.project_dir.clone();
    model.materials.refresh_files(&dir);
    model.materials.set_status(
        true,
        format!("Found {} material file(s)", model.materials.files.len()),
    );
}

pub fn materials_apply_pbr(model: &mut EditorModel) {
    let Some(idx) = model.materials.selected else {
        model
            .materials
            .set_status(false, "no material selected".to_owned());
        return;
    };
    let Some(mat) = model.materials.materials.get(idx).cloned() else {
        model
            .materials
            .set_status(false, "no material selected".to_owned());
        return;
    };
    match mat.pbr.validate() {
        Ok(()) => {
            let mut next_desc = mat.desc.clone();
            match mat.pbr.apply_to(&mut next_desc) {
                Ok(()) => {
                    if let Some(slot) = model.materials.materials.get_mut(idx) {
                        slot.desc = next_desc;
                        slot.dirty = true;
                    }
                    model.materials.set_status(true, "PBR applied".to_owned());
                }
                Err(err) => {
                    let msg = err.to_string();
                    model.materials.set_status(false, msg.clone());
                    model.log_error(&msg);
                }
            }
        }
        Err(err) => {
            let msg = err.to_string();
            model.materials.set_status(false, msg.clone());
            model.log_error(&msg);
        }
    }
}

pub fn materials_add_texture(model: &mut EditorModel) {
    match model.materials.add_texture_slot() {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_remove_texture(model: &mut EditorModel) {
    match model.materials.remove_selected_texture() {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_add_param(model: &mut EditorModel) {
    match model.materials.add_custom_param() {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

pub fn materials_remove_param(model: &mut EditorModel) {
    match model.materials.remove_selected_param() {
        Ok(()) => {
            let msg = model.materials.status.clone();
            model.log_info(&msg);
        }
        Err(err) => {
            model.materials.set_status(false, err.clone());
            model.log_error(&err);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let mut dir = std::env::temp_dir();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        dir.push(format!(
            "threetone_materials_ui_{name}_{}_{}",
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
    fn new_material_is_valid_and_pbr_defaults() {
        let mat = EditableMaterial::new_default("mat_1").expect("mat");
        assert_eq!(mat.desc.name(), "mat_1");
        assert!(mat.pbr.validate().is_ok());
        assert_eq!(mat.pbr.base_color, [1.0, 1.0, 1.0, 1.0]);
        assert!((mat.pbr.metallic - 0.0).abs() < 1e-6);
        assert!((mat.pbr.roughness - 0.55).abs() < 1e-6);
        assert!(mat.desc.value("u_albedo").is_some());
    }

    #[test]
    fn pbr_edit_validation_rejects_out_of_range_and_nan() {
        let dir = temp_dir("pbr");
        let mut state = MaterialsState::new(&dir);
        assert!(state.selected.is_some());
        let before = state.selected_material().expect("sel").pbr;
        let err = state
            .set_pbr_component(PbrComponent::Metallic, "1.5")
            .unwrap_err();
        assert!(!err.is_empty());
        let after = state.selected_material().expect("sel").pbr;
        assert_eq!(before, after, "state must not mutate on invalid edit");

        let err = state
            .set_pbr_component(PbrComponent::Roughness, "NaN")
            .unwrap_err();
        assert!(!err.is_empty());
        let after2 = state.selected_material().expect("sel").pbr;
        assert_eq!(before, after2);

        let err = state
            .set_pbr_component(PbrComponent::AlbedoR, "-0.1")
            .unwrap_err();
        assert!(!err.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_duplicate_delete_preserve_state_on_error() {
        let dir = temp_dir("rename");
        let mut state = MaterialsState::new(&dir);
        state.new_material().expect("new");
        let first = state.materials[0].desc.name().to_owned();
        let err = state.rename_selected(&first).unwrap_err();
        assert!(err.contains("already used"));

        let count = state.materials.len();
        let err = state.rename_selected("bad name").unwrap_err();
        assert!(!err.is_empty());
        assert_eq!(state.materials.len(), count);

        state.select(0);
        state.duplicate_selected().expect("dup");
        assert_eq!(state.materials.len(), count + 1);
        let names: Vec<String> = state
            .materials
            .iter()
            .map(|m| m.desc.name().to_owned())
            .collect();
        let mut sorted = names.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "names must remain unique");

        state.delete_selected().expect("delete");
        assert_eq!(state.materials.len(), count);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_load_roundtrip_and_rejects_broken_ogon() {
        let dir = temp_dir("roundtrip");
        let mut state = MaterialsState::new(&dir);
        state.select(0);
        state
            .set_pbr_component(PbrComponent::AlbedoR, "0.25")
            .expect("albedo");
        state
            .set_pbr_component(PbrComponent::Metallic, "1.0")
            .expect("metallic");
        state.add_texture_slot().expect("tex");
        state.set_texture_slot(0, "checker").expect("slot");
        let path = state.save_selected(&dir).expect("save");
        assert!(path.exists());
        let text = fs::read_to_string(&path).expect("read");
        assert!(text.contains("3tone.material"));

        let mut loaded = MaterialsState::new(&dir);
        loaded.refresh_files(&dir);
        assert!(!loaded.files.is_empty());
        loaded.select_file(0);
        loaded.load_selected_file(&dir).expect("load");
        let mat = loaded.selected_material().expect("selected");
        assert!((mat.pbr.base_color[0] - 0.25).abs() < 1e-6);
        assert!((mat.pbr.metallic - 1.0).abs() < 1e-6);
        assert_eq!(mat.desc.texture("u_texture"), Some("checker"));

        // Broken OGON / JSON must be rejected without mutating state.
        let before = loaded.clone();
        let bad = dir.join("assets/materials/bad.material.ogon");
        write_file(&bad, b"{\"schema\":1}");
        let err = loaded.load_path(&bad).unwrap_err();
        assert!(!err.is_empty());
        assert_eq!(loaded.materials.len(), before.materials.len());
        assert_eq!(loaded.selected, before.selected);

        let bad2 = dir.join("assets/materials/bad2.material.ogon");
        write_file(&bad2, b"#!ogon version 1.0\n@Broken nope (");
        let err = loaded.load_path(&bad2).unwrap_err();
        assert!(!err.is_empty());
        assert_eq!(loaded.materials.len(), before.materials.len());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_is_deterministic_and_filters_ogon() {
        let dir = temp_dir("scan");
        let mdir = MaterialsState::materials_dir(&dir);
        write_file(&mdir.join("b.material.ogon"), b"x");
        write_file(&mdir.join("a.ogon"), b"x");
        write_file(&mdir.join("note.txt"), b"x");
        let mut state = MaterialsState::new(&dir);
        state.refresh_files(&dir);
        let names: Vec<String> = state
            .files
            .iter()
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_owned))
            .collect();
        assert_eq!(
            names,
            vec!["a.ogon".to_owned(), "b.material.ogon".to_owned()]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn add_and_remove_custom_param() {
        let dir = temp_dir("param");
        let mut state = MaterialsState::new(&dir);
        state.new_param_name = "u_custom".to_owned();
        state.new_param_value = "1.5".to_owned();
        state.new_param_kind = MaterialParamKind::Float;
        state.add_custom_param().expect("add");
        let mat = state.selected_material().expect("sel");
        assert!(mat.desc.value("u_custom").is_some());
        let extras = extra_params(mat);
        assert!(extras.iter().any(|(n, _)| n == "u_custom"));
        state.selected_param = extras
            .iter()
            .position(|(n, _)| n == "u_custom")
            .expect("idx");
        state.remove_selected_param().expect("remove");
        let mat = state.selected_material().expect("sel");
        assert!(mat.desc.value("u_custom").is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}
