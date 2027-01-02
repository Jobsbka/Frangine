use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use threetone::dialogue::{DialogueGraph, DialogueSession, DialogueState};
use threetone::scenario::{
    LocalizedText, ScenarioChapter, ScenarioDialogue, ScenarioDocument, ScenarioObjective,
    ScenarioScene, ScenarioValue, ScenarioVariable, ScenarioVariableKind, SCENARIO_SCHEMA_VERSION,
};

use threetone::scenario_runtime::{
    ObjectiveStatus, RuntimeEventKind, RuntimeInitialState, StoryRuntime,
};

pub const MAX_PREVIEW_LOG_LINES: usize = 200;
static STORY_SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StoryEditField {
    ChapterTitleRu,
    ChapterTitleEn,
    SceneTitleRu,
    SceneTitleEn,
    SceneSummary,
    ObjectiveRu,
    ObjectiveEn,
    NodeSpeaker,
    NodeLine(usize),
    ChoiceText,
    ChoiceNext,
    NodeNext,
}

#[derive(Clone, Debug)]
pub struct StoryWorkspaceState {
    pub path: PathBuf,
    pub document: ScenarioDocument,
    pub selected_chapter: usize,
    pub selected_scene: usize,
    pub selected_objective: usize,
    pub selected_dialogue: usize,
    pub selected_node: usize,
    pub selected_choice: usize,
    pub dirty: bool,
    pub last_status: String,
    pub last_error: Option<String>,
    pub preview: StoryPreviewState,
    pub preview_runtime: Option<StoryPreviewRuntime>,
    pub runtime_preview: StoryRuntimePreviewState,
    pub edit_field: Option<StoryEditField>,
    pub edit_buffer: String,
}

#[derive(Clone, Debug, Default)]
pub struct StoryPreviewState {
    pub scene_id: Option<String>,
    pub dialogue_id: Option<String>,
    pub active_node_id: Option<String>,
    pub active_text: String,
    pub active_speaker: String,
    pub choices: Vec<StoryPreviewChoice>,
    pub awaiting_choice: bool,
    pub ended: bool,
    pub log: Vec<String>,
    pub vars: BTreeMap<String, String>,
}

#[derive(Clone, Debug)]
pub struct StoryPreviewChoice {
    pub index: usize,
    pub text: String,
    pub available: bool,
}

#[derive(Clone, Debug)]
pub struct StoryValidationReport {
    pub ok: bool,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct StoryPreviewRuntime {
    pub session: DialogueSession,
}

#[derive(Clone, Debug, Default)]
pub struct StoryRuntimePreviewState {
    pub runtime: Option<StoryRuntime>,
    pub active: bool,
    pub selected_next_scene: usize,
    pub selected_objective: usize,
    pub selected_dialogue: usize,
    pub selected_variable: usize,
    pub variable_input: String,
    pub status: String,
    pub error: Option<String>,
    pub log: Vec<String>,
}

impl StoryWorkspaceState {
    pub fn new(project_dir: &Path) -> Self {
        Self {
            path: story_path(project_dir),
            document: default_story_document(),
            selected_chapter: 0,
            selected_scene: 0,
            selected_objective: 0,
            selected_dialogue: 0,
            selected_node: 0,
            selected_choice: 0,
            dirty: false,
            last_status: String::new(),
            last_error: None,
            preview: StoryPreviewState::default(),
            preview_runtime: None,
            runtime_preview: StoryRuntimePreviewState::default(),
            edit_field: None,
            edit_buffer: String::new(),
        }
    }

    pub fn set_project_dir(&mut self, project_dir: &Path) {
        self.path = story_path(project_dir);
    }

    pub fn reset_default(&mut self) {
        self.document = default_story_document();
        self.selected_chapter = 0;
        self.selected_scene = 0;
        self.selected_objective = 0;
        self.selected_dialogue = 0;
        self.selected_node = 0;
        self.selected_choice = 0;
        self.dirty = false;
        self.last_error = None;
        self.last_status = "Создан новый сценарий".to_string();
        self.preview = StoryPreviewState::default();
        self.preview_runtime = None;
        self.runtime_preview = StoryRuntimePreviewState::default();
        self.edit_field = None;
        self.edit_buffer.clear();
    }

    pub fn load_from_project(&mut self, project_dir: &Path) -> Result<bool, String> {
        let path = story_path(project_dir);
        self.path = path.clone();
        if !path.exists() {
            self.reset_default();
            self.path = path;
            self.last_status = "Файл сценария не найден, создан новый документ".to_string();
            return Ok(false);
        }
        if !path.is_file() {
            return Err(format!(
                "Путь сценария не является файлом: '{}'",
                path.display()
            ));
        }
        let text = fs::read_to_string(&path).map_err(|error| {
            format!(
                "Не удалось прочитать сценарий '{}': {error}",
                path.display()
            )
        })?;
        let document = parse_story_ogon(&text, &path)?;
        self.document = document;
        self.clamp_selection();
        self.dirty = false;
        self.last_error = None;
        self.last_status = format!("Сценарий загружен: {}", path.display());
        self.preview = StoryPreviewState::default();
        self.preview_runtime = None;
        self.runtime_preview = StoryRuntimePreviewState::default();
        self.edit_field = None;
        self.edit_buffer.clear();
        Ok(true)
    }

    pub fn save_to_project(&mut self, project_dir: &Path) -> Result<(), String> {
        let path = story_path(project_dir);
        let text = serialize_story_ogon(&self.document)?;
        write_atomic(&path, &text)?;
        self.path = path;
        self.dirty = false;
        self.last_error = None;
        self.last_status = format!("Сценарий сохранён: {}", self.path.display());
        Ok(())
    }

    pub fn validate(&mut self) -> StoryValidationReport {
        match self.document.validate() {
            Ok(()) => {
                let unreachable = self.document.unreachable_scenes();
                let message = if unreachable.is_empty() {
                    "Сценарий валиден".to_string()
                } else {
                    format!(
                        "Сценарий валиден (недостижимые сцены: {})",
                        unreachable.join(", ")
                    )
                };
                self.last_error = None;
                self.last_status.clone_from(&message);
                StoryValidationReport { ok: true, message }
            }
            Err(error) => {
                let message = format!("Ошибка валидации сценария: {error}");
                self.last_error = Some(message.clone());
                self.last_status.clone_from(&message);
                StoryValidationReport { ok: false, message }
            }
        }
    }

    pub fn current_chapter(&self) -> Option<&ScenarioChapter> {
        self.document.chapters.get(self.selected_chapter)
    }
    pub fn current_scene_id(&self) -> Option<String> {
        let chapter = self.current_chapter()?;
        chapter.scenes.get(self.selected_scene).cloned()
    }
    pub fn current_scene(&self) -> Option<&ScenarioScene> {
        let scene_id = self.current_scene_id()?;
        self.document.scenes.get(&scene_id)
    }
    pub fn current_dialogue(&self) -> Option<&ScenarioDialogue> {
        let scene = self.current_scene()?;
        scene.dialogues.get(self.selected_dialogue)
    }

    pub fn clamp_selection(&mut self) {
        if self.document.chapters.is_empty() {
            self.selected_chapter = 0;
        } else if self.selected_chapter >= self.document.chapters.len() {
            self.selected_chapter = self.document.chapters.len() - 1;
        }
        let scene_count = self
            .current_chapter()
            .map_or(0, |chapter| chapter.scenes.len());
        if scene_count == 0 {
            self.selected_scene = 0;
        } else if self.selected_scene >= scene_count {
            self.selected_scene = scene_count - 1;
        }
        let objective_count = self.current_scene().map_or(0, |s| s.objectives.len());
        if objective_count == 0 {
            self.selected_objective = 0;
        } else if self.selected_objective >= objective_count {
            self.selected_objective = objective_count - 1;
        }
        let dialogue_count = self.current_scene().map_or(0, |s| s.dialogues.len());
        if dialogue_count == 0 {
            self.selected_dialogue = 0;
        } else if self.selected_dialogue >= dialogue_count {
            self.selected_dialogue = dialogue_count - 1;
        }
        let node_count = self.current_dialogue().map_or(0, |d| d.graph.nodes.len());
        if node_count == 0 {
            self.selected_node = 0;
        } else if self.selected_node >= node_count {
            self.selected_node = node_count - 1;
        }
        let choice_count = self
            .current_dialogue()
            .and_then(|d| d.graph.nodes.get(self.selected_node))
            .map_or(0, |n| n.choices.len());
        if choice_count == 0 {
            self.selected_choice = 0;
        } else if self.selected_choice >= choice_count {
            self.selected_choice = choice_count - 1;
        }
    }

    fn commit(&mut self, next: ScenarioDocument, status: String) -> Result<(), String> {
        next.validate()
            .map_err(|error| format!("Изменение отклонено: {error}"))?;
        self.document = next;
        self.dirty = true;
        self.last_error = None;
        self.last_status = status;
        self.clamp_selection();
        self.preview_runtime = None;
        self.preview.ended = false;
        self.preview.awaiting_choice = false;
        if self.runtime_preview.active {
            self.runtime_preview = StoryRuntimePreviewState {
                status: "Предпросмотр сценария сброшен после изменения документа".to_string(),
                ..StoryRuntimePreviewState::default()
            };
        }
        Ok(())
    }

    pub fn add_chapter(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let id = next_unique_id("chapter", next.chapters.iter().map(|c| c.id.as_str()));
        let scene_id = next_unique_id("scene", next.scenes.keys().map(String::as_str));
        next.scenes.insert(
            scene_id.clone(),
            ScenarioScene {
                id: scene_id.clone(),
                title: LocalizedText::new("Новая сцена", "New scene"),
                summary: None,
                location: None,
                objectives: Vec::new(),
                dialogues: Vec::new(),
                notes: None,
                next_scenes: Vec::new(),
            },
        );
        next.chapters.push(ScenarioChapter {
            id: id.clone(),
            title: LocalizedText::new("Новая глава", "New chapter"),
            summary: None,
            scenes: vec![scene_id],
        });
        self.selected_chapter = next.chapters.len().saturating_sub(1);
        self.selected_scene = 0;
        self.commit(next, format!("Добавлена глава {id}"))
    }
    pub fn remove_chapter(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        if next.chapters.len() <= 1 {
            return Err("Нельзя удалить последнюю главу".to_string());
        }
        if self.selected_chapter >= next.chapters.len() {
            return Err("Глава не выбрана".to_string());
        }
        let removed = next.chapters.remove(self.selected_chapter);
        for scene_id in &removed.scenes {
            next.scenes.remove(scene_id);
        }
        if next
            .start_scene
            .as_ref()
            .is_some_and(|id| !next.scenes.contains_key(id))
        {
            next.start_scene = next.scenes.keys().next().cloned();
        }
        let scene_ids: BTreeSet<String> = next.scenes.keys().cloned().collect();
        for scene in next.scenes.values_mut() {
            scene.next_scenes.retain(|id| scene_ids.contains(id));
        }
        self.commit(next, format!("Удалена глава {}", removed.id))
    }
    pub fn add_scene(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let chapter_index = self.selected_chapter;
        let chapter = next
            .chapters
            .get_mut(chapter_index)
            .ok_or_else(|| "Глава не выбрана".to_string())?;
        let scene_id = next_unique_id("scene", next.scenes.keys().map(String::as_str));
        chapter.scenes.push(scene_id.clone());
        next.scenes.insert(
            scene_id.clone(),
            ScenarioScene {
                id: scene_id.clone(),
                title: LocalizedText::new("Новая сцена", "New scene"),
                summary: None,
                location: None,
                objectives: Vec::new(),
                dialogues: Vec::new(),
                notes: None,
                next_scenes: Vec::new(),
            },
        );
        self.selected_scene = chapter.scenes.len().saturating_sub(1);
        self.commit(next, format!("Добавлена сцена {scene_id}"))
    }
    pub fn remove_scene(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let chapter = next
            .chapters
            .get_mut(self.selected_chapter)
            .ok_or_else(|| "Глава не выбрана".to_string())?;
        if chapter.scenes.len() <= 1 {
            return Err("Нельзя удалить последнюю сцену главы".to_string());
        }
        if self.selected_scene >= chapter.scenes.len() {
            return Err("Сцена не выбрана".to_string());
        }
        let scene_id = chapter.scenes.remove(self.selected_scene);
        next.scenes.remove(&scene_id);
        if next.start_scene.as_ref().is_some_and(|id| id == &scene_id) {
            next.start_scene = next.scenes.keys().next().cloned();
        }
        let scene_ids: BTreeSet<String> = next.scenes.keys().cloned().collect();
        for scene in next.scenes.values_mut() {
            scene.next_scenes.retain(|id| scene_ids.contains(id));
        }
        self.commit(next, format!("Удалена сцена {scene_id}"))
    }
    pub fn move_scene_up(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let chapter = next
            .chapters
            .get_mut(self.selected_chapter)
            .ok_or_else(|| "Глава не выбрана".to_string())?;
        let i = self.selected_scene;
        if i == 0 || i >= chapter.scenes.len() {
            return Err("Сцену нельзя поднять".to_string());
        }
        chapter.scenes.swap(i - 1, i);
        self.selected_scene -= 1;
        self.commit(next, "Сцена перемещена вверх".to_string())
    }
    pub fn move_scene_down(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let chapter = next
            .chapters
            .get_mut(self.selected_chapter)
            .ok_or_else(|| "Глава не выбрана".to_string())?;
        let i = self.selected_scene;
        if i + 1 >= chapter.scenes.len() {
            return Err("Сцену нельзя опустить".to_string());
        }
        chapter.scenes.swap(i, i + 1);
        self.selected_scene += 1;
        self.commit(next, "Сцена перемещена вниз".to_string())
    }
    pub fn set_chapter_title(&mut self, ru: String, en: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let chapter = next
            .chapters
            .get_mut(self.selected_chapter)
            .ok_or_else(|| "Глава не выбрана".to_string())?;
        chapter.title = LocalizedText::new(ru, en);
        self.commit(next, "Заголовок главы обновлён".to_string())
    }
    pub fn set_scene_title(&mut self, ru: String, en: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        scene.title = LocalizedText::new(ru, en);
        self.commit(next, "Заголовок сцены обновлён".to_string())
    }
    pub fn set_scene_summary(&mut self, summary: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        scene.summary = if summary.trim().is_empty() {
            None
        } else {
            Some(summary)
        };
        self.commit(next, "Описание сцены обновлено".to_string())
    }
    pub fn add_objective(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let id = next_unique_id("obj", scene.objectives.iter().map(|o| o.id.as_str()));
        scene.objectives.push(ScenarioObjective {
            id: id.clone(),
            text: LocalizedText::new("Новая цель", "New objective"),
            condition: None,
            effects: Vec::new(),
        });
        self.selected_objective = scene.objectives.len().saturating_sub(1);
        self.commit(next, format!("Добавлена цель {id}"))
    }
    pub fn remove_objective(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        if self.selected_objective >= scene.objectives.len() {
            return Err("Цель не выбрана".to_string());
        }
        let removed = scene.objectives.remove(self.selected_objective);
        self.commit(next, format!("Удалена цель {}", removed.id))
    }
    pub fn set_objective_text(&mut self, ru: String, en: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let obj = scene
            .objectives
            .get_mut(self.selected_objective)
            .ok_or_else(|| "Цель не выбрана".to_string())?;
        obj.text = LocalizedText::new(ru, en);
        self.commit(next, "Текст цели обновлён".to_string())
    }
    pub fn add_dialogue(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let id = next_unique_id("dlg", scene.dialogues.iter().map(|d| d.id.as_str()));
        scene.dialogues.push(ScenarioDialogue {
            id: id.clone(),
            title: Some(LocalizedText::new("Новый диалог", "New dialogue")),
            graph: DialogueGraph {
                version: 1,
                start: Some("n_start".to_string()),
                title: Some(id.clone()),
                nodes: vec![threetone::dialogue::DialogueNode {
                    id: "n_start".to_string(),
                    speaker: "Narrator".to_string(),
                    portrait: None,
                    lines: vec!["...".to_string()],
                    next: None,
                    choices: Vec::new(),
                    on_enter: Vec::new(),
                }],
            },
        });
        self.selected_dialogue = scene.dialogues.len().saturating_sub(1);
        self.selected_node = 0;
        self.commit(next, format!("Добавлен диалог {id}"))
    }
    pub fn remove_dialogue(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        if self.selected_dialogue >= scene.dialogues.len() {
            return Err("Диалог не выбран".to_string());
        }
        let removed = scene.dialogues.remove(self.selected_dialogue);
        self.commit(next, format!("Удалён диалог {}", removed.id))
    }
    pub fn add_node(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let id = next_unique_id("n", dialogue.graph.nodes.iter().map(|n| n.id.as_str()));
        dialogue
            .graph
            .nodes
            .push(threetone::dialogue::DialogueNode {
                id: id.clone(),
                speaker: "Speaker".to_string(),
                portrait: None,
                lines: vec!["Новая реплика".to_string()],
                next: None,
                choices: Vec::new(),
                on_enter: Vec::new(),
            });
        self.selected_node = dialogue.graph.nodes.len().saturating_sub(1);
        self.commit(next, format!("Добавлен узел {id}"))
    }
    pub fn remove_node(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        if dialogue.graph.nodes.len() <= 1 {
            return Err("Нельзя удалить последний узел диалога".to_string());
        }
        if self.selected_node >= dialogue.graph.nodes.len() {
            return Err("Узел не выбран".to_string());
        }
        let removed = dialogue.graph.nodes.remove(self.selected_node);
        if dialogue.graph.start.as_deref() == Some(removed.id.as_str()) {
            dialogue.graph.start = dialogue.graph.nodes.first().map(|n| n.id.clone());
        }
        for node in &mut dialogue.graph.nodes {
            if node.next.as_deref() == Some(removed.id.as_str()) {
                node.next = None;
            }
            for choice in &mut node.choices {
                if choice.next.as_deref() == Some(removed.id.as_str()) {
                    choice.next = None;
                }
            }
        }
        self.commit(next, format!("Удалён узел {}", removed.id))
    }
    pub fn set_start_node(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        dialogue.graph.start = Some(node.id.clone());
        let id = node.id.clone();
        self.commit(next, format!("Стартовый узел: {id}"))
    }
    pub fn set_node_speaker(&mut self, speaker: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        node.speaker = speaker;
        self.commit(next, "Спикер узла обновлён".to_string())
    }
    pub fn set_node_line(&mut self, line_index: usize, text: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        let line = node
            .lines
            .get_mut(line_index)
            .ok_or_else(|| "Строка не выбрана".to_string())?;
        *line = text;
        self.commit(next, "Реплика обновлена".to_string())
    }
    pub fn add_line(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        node.lines.push("Новая реплика".to_string());
        self.commit(next, "Реплика добавлена".to_string())
    }
    pub fn remove_line(&mut self, line_index: usize) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        if node.lines.len() <= 1 {
            return Err("Нельзя удалить последнюю реплику узла".to_string());
        }
        if line_index >= node.lines.len() {
            return Err("Строка не выбрана".to_string());
        }
        node.lines.remove(line_index);
        self.commit(next, "Реплика удалена".to_string())
    }
    pub fn add_choice(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        node.next = None;
        node.choices.push(threetone::dialogue::DialogueChoice {
            text: "Новый выбор".to_string(),
            next: None,
            condition: None,
            effects: Vec::new(),
        });
        self.selected_choice = node.choices.len().saturating_sub(1);
        self.commit(next, "Выбор добавлен".to_string())
    }
    pub fn remove_choice(&mut self) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        if self.selected_choice >= node.choices.len() {
            return Err("Выбор не выбран".to_string());
        }
        node.choices.remove(self.selected_choice);
        self.commit(next, "Выбор удалён".to_string())
    }
    pub fn set_choice_text(&mut self, text: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        let choice = node
            .choices
            .get_mut(self.selected_choice)
            .ok_or_else(|| "Выбор не выбран".to_string())?;
        choice.text = text;
        self.commit(next, "Текст выбора обновлён".to_string())
    }
    pub fn set_choice_next(&mut self, next_node: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        let choice = node
            .choices
            .get_mut(self.selected_choice)
            .ok_or_else(|| "Выбор не выбран".to_string())?;
        choice.next = if next_node.trim().is_empty() {
            None
        } else {
            Some(next_node)
        };
        self.commit(next, "Переход выбора обновлён".to_string())
    }
    pub fn set_node_next(&mut self, next_node: String) -> Result<(), String> {
        let mut next = self.document.clone();
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let scene = next
            .scenes
            .get_mut(&scene_id)
            .ok_or_else(|| "Сцена не найдена".to_string())?;
        let dialogue = scene
            .dialogues
            .get_mut(self.selected_dialogue)
            .ok_or_else(|| "Диалог не выбран".to_string())?;
        let node = dialogue
            .graph
            .nodes
            .get_mut(self.selected_node)
            .ok_or_else(|| "Узел не выбран".to_string())?;
        if !node.choices.is_empty() && !next_node.trim().is_empty() {
            return Err(
                "У узла с выборами нельзя задать next: очистите выборы или next".to_string(),
            );
        }
        node.next = if next_node.trim().is_empty() {
            None
        } else {
            Some(next_node)
        };
        self.commit(next, "Переход узла обновлён".to_string())
    }

    pub fn begin_edit(&mut self, field: StoryEditField, initial: String) {
        self.edit_field = Some(field);
        self.edit_buffer = initial;
    }
    pub fn cancel_edit(&mut self) {
        self.edit_field = None;
        self.edit_buffer.clear();
    }
    pub fn apply_edit(&mut self) -> Result<(), String> {
        let Some(field) = self.edit_field.clone() else {
            return Err("Нет активного поля редактирования".to_string());
        };
        let value = self.edit_buffer.clone();
        let result = match field {
            StoryEditField::ChapterTitleRu => {
                let en = self
                    .current_chapter()
                    .map(|c| c.title.en.clone())
                    .unwrap_or_default();
                self.set_chapter_title(value, en)
            }
            StoryEditField::ChapterTitleEn => {
                let ru = self
                    .current_chapter()
                    .map(|c| c.title.ru.clone())
                    .unwrap_or_default();
                self.set_chapter_title(ru, value)
            }
            StoryEditField::SceneTitleRu => {
                let en = self
                    .current_scene()
                    .map(|s| s.title.en.clone())
                    .unwrap_or_default();
                self.set_scene_title(value, en)
            }
            StoryEditField::SceneTitleEn => {
                let ru = self
                    .current_scene()
                    .map(|s| s.title.ru.clone())
                    .unwrap_or_default();
                self.set_scene_title(ru, value)
            }
            StoryEditField::SceneSummary => self.set_scene_summary(value),
            StoryEditField::ObjectiveRu => {
                let en = self
                    .current_scene()
                    .and_then(|s| s.objectives.get(self.selected_objective))
                    .map(|o| o.text.en.clone())
                    .unwrap_or_default();
                self.set_objective_text(value, en)
            }
            StoryEditField::ObjectiveEn => {
                let ru = self
                    .current_scene()
                    .and_then(|s| s.objectives.get(self.selected_objective))
                    .map(|o| o.text.ru.clone())
                    .unwrap_or_default();
                self.set_objective_text(ru, value)
            }
            StoryEditField::NodeSpeaker => self.set_node_speaker(value),
            StoryEditField::NodeLine(index) => self.set_node_line(index, value),
            StoryEditField::ChoiceText => self.set_choice_text(value),
            StoryEditField::ChoiceNext => self.set_choice_next(value),
            StoryEditField::NodeNext => self.set_node_next(value),
        };
        if result.is_ok() {
            self.edit_field = None;
            self.edit_buffer.clear();
        }
        result
    }

    pub fn runtime_preview_start(&mut self) -> Result<(), String> {
        let report = self.validate();
        if !report.ok {
            self.runtime_preview.error = Some(report.message.clone());
            self.runtime_preview.status.clone_from(&report.message);
            return Err(report.message);
        }
        let runtime = StoryRuntime::new(&self.document, RuntimeInitialState::default())
            .map_err(|error| format!("Не удалось запустить предпросмотр сценария: {error}"))?;
        let mut preview = StoryRuntimePreviewState {
            active: true,
            status: "Предпросмотр сценария запущен".to_string(),
            ..StoryRuntimePreviewState::default()
        };
        push_runtime_log(&mut preview.log, "runtime: started".to_string());
        push_runtime_log(
            &mut preview.log,
            format!(
                "scene: {} / chapter: {}",
                runtime.current_scene(),
                runtime.current_chapter()
            ),
        );
        if let Some(objective) = runtime.current_objective() {
            push_runtime_log(&mut preview.log, format!("objective: {objective}"));
        }
        preview.runtime = Some(runtime);
        self.runtime_preview = preview;
        self.last_error = None;
        self.last_status = "Предпросмотр сценария запущен".to_string();
        Ok(())
    }

    pub fn runtime_preview_stop(&mut self) {
        self.runtime_preview = StoryRuntimePreviewState {
            status: "Предпросмотр сценария остановлен".to_string(),
            ..StoryRuntimePreviewState::default()
        };
        self.last_error = None;
        self.last_status = "Предпросмотр сценария остановлен".to_string();
    }

    pub fn runtime_preview_reset(&mut self) -> Result<(), String> {
        self.runtime_preview_stop();
        self.runtime_preview_start()
    }

    pub(crate) fn runtime_preview_sync_error(&mut self, error: String) {
        self.runtime_preview.error = Some(error.clone());
        self.runtime_preview.status.clone_from(&error);
        push_runtime_log(&mut self.runtime_preview.log, format!("error: {error}"));
        self.last_error = Some(error);
    }

    fn runtime_preview_sync_ok(&mut self, status: String) {
        self.runtime_preview.error = None;
        self.runtime_preview.status = status.clone();
        push_runtime_log(&mut self.runtime_preview.log, status.clone());
        self.last_error = None;
        self.last_status = status;
    }

    pub fn runtime_preview_advance_scene(&mut self) -> Result<(), String> {
        let selected = self.runtime_preview.selected_next_scene;
        let target = {
            if !self.runtime_preview.active {
                let e = "Предпросмотр сценария не запущен".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            }
            let Some(runtime) = self.runtime_preview.runtime.as_ref() else {
                let e = "Предпросмотр сценария не инициализирован".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            runtime
                .next_scenes()
                .get(selected)
                .cloned()
                .ok_or_else(|| "Следующая сцена не выбрана".to_string())
        };
        let target = match target {
            Ok(v) => v,
            Err(e) => {
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            }
        };
        if !self.runtime_preview.active {
            let e = "Предпросмотр сценария не запущен".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        }
        let Some(runtime) = self.runtime_preview.runtime.as_mut() else {
            let e = "Предпросмотр сценария не инициализирован".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        };
        if let Err(error) = runtime.advance_scene_to(&target) {
            let msg = format!("Не удалось перейти к сцене '{target}': {error}");
            self.runtime_preview_sync_error(msg.clone());
            return Err(msg);
        }
        self.runtime_preview.selected_next_scene = 0;
        self.runtime_preview.selected_objective = 0;
        self.runtime_preview.selected_dialogue = 0;
        self.runtime_preview_sync_ok(format!("Переход к сцене: {target}"));
        Ok(())
    }

    pub fn runtime_preview_complete_objective(&mut self) -> Result<(), String> {
        let (scene_id, objective_id) = {
            if !self.runtime_preview.active {
                let e = "Предпросмотр сценария не запущен".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            }
            let Some(runtime) = self.runtime_preview.runtime.as_ref() else {
                let e = "Предпросмотр сценария не инициализирован".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            let scene_id = runtime.current_scene().to_string();
            let Some(scene) = runtime.scenario().scene(&scene_id) else {
                let e = "Текущая сцена не найдена в сценарии".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            let Some(objective) = scene
                .objectives
                .get(self.runtime_preview.selected_objective)
            else {
                let e = "Цель не выбрана".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            (scene_id, objective.id.clone())
        };
        let Some(runtime) = self.runtime_preview.runtime.as_mut() else {
            let e = "Предпросмотр сценария не инициализирован".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        };
        if let Err(error) = runtime.complete_objective(&objective_id) {
            let msg = format!("Не удалось завершить цель '{objective_id}': {error}");
            self.runtime_preview_sync_error(msg.clone());
            return Err(msg);
        }
        self.runtime_preview_sync_ok(format!(
            "Цель завершена: {objective_id} (scene: {scene_id})"
        ));
        Ok(())
    }

    pub fn runtime_preview_set_objective_status(
        &mut self,
        status: ObjectiveStatus,
    ) -> Result<(), String> {
        let (scene_id, objective_id) = {
            if !self.runtime_preview.active {
                let e = "Предпросмотр сценария не запущен".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            }
            let Some(runtime) = self.runtime_preview.runtime.as_ref() else {
                let e = "Предпросмотр сценария не инициализирован".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            let scene_id = runtime.current_scene().to_string();
            let Some(scene) = runtime.scenario().scene(&scene_id) else {
                let e = "Текущая сцена не найдена в сценарии".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            let Some(objective) = scene
                .objectives
                .get(self.runtime_preview.selected_objective)
            else {
                let e = "Цель не выбрана".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            (scene_id, objective.id.clone())
        };
        let Some(runtime) = self.runtime_preview.runtime.as_mut() else {
            let e = "Предпросмотр сценария не инициализирован".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        };
        if let Err(error) = runtime.set_objective_status(&scene_id, &objective_id, status) {
            let msg = format!("Не удалось изменить статус цели '{objective_id}': {error}");
            self.runtime_preview_sync_error(msg.clone());
            return Err(msg);
        }
        self.runtime_preview_sync_ok(format!(
            "Статус цели: {objective_id} -> {}",
            status.as_str()
        ));
        Ok(())
    }

    pub fn runtime_preview_set_variable(&mut self) -> Result<(), String> {
        let (name, kind, input) = {
            if !self.runtime_preview.active {
                let e = "Предпросмотр сценария не запущен".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            }
            let Some(runtime) = self.runtime_preview.runtime.as_ref() else {
                let e = "Предпросмотр сценария не инициализирован".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            let Some((name, var)) = runtime
                .scenario()
                .variables
                .iter()
                .nth(self.runtime_preview.selected_variable)
            else {
                let e = "Переменная не выбрана".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            (
                name.clone(),
                var.kind,
                self.runtime_preview.variable_input.clone(),
            )
        };
        let value = match parse_runtime_variable_value(kind, &input) {
            Ok(v) => v,
            Err(e) => {
                let msg = format!("Неверное значение переменной '{name}': {e}");
                self.runtime_preview_sync_error(msg.clone());
                return Err(msg);
            }
        };
        let Some(runtime) = self.runtime_preview.runtime.as_mut() else {
            let e = "Предпросмотр сценария не инициализирован".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        };
        if let Err(error) = runtime.set_variable(&name, value.clone()) {
            let msg = format!("Не удалось задать переменную '{name}': {error}");
            self.runtime_preview_sync_error(msg.clone());
            return Err(msg);
        }
        self.runtime_preview_sync_ok(format!(
            "Переменная обновлена: {name} = {}",
            scenario_value_display(&value)
        ));
        Ok(())
    }

    pub fn runtime_preview_start_dialogue(&mut self) -> Result<(), String> {
        let dialogue_id = {
            if !self.runtime_preview.active {
                let e = "Предпросмотр сценария не запущен".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            }
            let Some(runtime) = self.runtime_preview.runtime.as_ref() else {
                let e = "Предпросмотр сценария не инициализирован".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            let scene_id = runtime.current_scene().to_string();
            let Some(scene) = runtime.scenario().scene(&scene_id) else {
                let e = "Текущая сцена не найдена в сценарии".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            let Some(dialogue) = scene.dialogues.get(self.runtime_preview.selected_dialogue) else {
                let e = "Диалог не выбран".to_string();
                self.runtime_preview_sync_error(e.clone());
                return Err(e);
            };
            dialogue.id.clone()
        };
        let Some(runtime) = self.runtime_preview.runtime.as_mut() else {
            let e = "Предпросмотр сценария не инициализирован".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        };
        if let Err(error) = runtime.start_dialogue(&dialogue_id) {
            let msg = format!("Не удалось запустить диалог '{dialogue_id}': {error}");
            self.runtime_preview_sync_error(msg.clone());
            return Err(msg);
        }
        self.runtime_preview_sync_ok(format!("Диалог запущен: {dialogue_id}"));
        Ok(())
    }

    pub fn runtime_preview_advance_dialogue(&mut self) -> Result<(), String> {
        if !self.runtime_preview.active {
            let e = "Предпросмотр сценария не запущен".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        }
        let Some(runtime) = self.runtime_preview.runtime.as_mut() else {
            let e = "Предпросмотр сценария не инициализирован".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        };
        let step = match runtime.advance_page() {
            Ok(step) => step,
            Err(error) => {
                let msg = format!("Не удалось выполнить шаг диалога: {error}");
                self.runtime_preview_sync_error(msg.clone());
                return Err(msg);
            }
        };
        let mut status = format!("Диалог: {:?}", step.outcome);
        if !step.events.is_empty() {
            let _ = write!(status, " (events: {})", step.events.len());
        }
        self.runtime_preview_sync_ok(status);
        Ok(())
    }

    pub fn runtime_preview_choose_dialogue(&mut self, index: usize) -> Result<(), String> {
        if !self.runtime_preview.active {
            let e = "Предпросмотр сценария не запущен".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        }
        let Some(runtime) = self.runtime_preview.runtime.as_mut() else {
            let e = "Предпросмотр сценария не инициализирован".to_string();
            self.runtime_preview_sync_error(e.clone());
            return Err(e);
        };
        let step = match runtime.choose(index) {
            Ok(step) => step,
            Err(error) => {
                let msg = format!("Не удалось выбрать вариант {index}: {error}");
                self.runtime_preview_sync_error(msg.clone());
                return Err(msg);
            }
        };
        let mut status = format!("Выбор {index}: {:?}", step.outcome);
        if !step.events.is_empty() {
            let _ = write!(status, " (events: {})", step.events.len());
        }
        self.runtime_preview_sync_ok(status);
        Ok(())
    }

    pub fn runtime_preview_log_lines(&self) -> Vec<String> {
        let Some(runtime) = &self.runtime_preview.runtime else {
            return self.runtime_preview.log.clone();
        };
        let mut lines = Vec::new();
        lines.push(format!("chapter: {}", runtime.current_chapter()));
        lines.push(format!("scene: {}", runtime.current_scene()));
        lines.push(format!(
            "objective: {}",
            runtime.current_objective().unwrap_or("-")
        ));
        lines.push(format!(
            "dialogue: {}",
            runtime
                .active_dialogue()
                .map_or_else(|| "-".to_string(), |(scene, dlg)| format!("{scene}:{dlg}"))
        ));
        lines.push(format!("at_end: {}", runtime.is_at_end()));
        for entry in runtime.log().iter().rev().take(20).rev() {
            lines.push(format!(
                "{}: {}",
                runtime_event_kind_name(entry.kind),
                entry.name
            ));
        }
        if lines.is_empty() {
            self.runtime_preview.log.clone()
        } else {
            lines
        }
    }

    pub fn runtime_preview_save(&self, project_dir: &Path) -> Result<(), String> {
        let runtime = self
            .runtime_preview
            .runtime
            .as_ref()
            .ok_or_else(|| "Нет активного предпросмотра сценария для сохранения".to_string())?;
        let text = runtime
            .to_ogon_string()
            .map_err(|error| format!("Не удалось сериализовать состояние рантайма: {error}"))?;
        let path = story_runtime_save_path(project_dir);
        write_atomic(&path, &text)?;
        Ok(())
    }

    pub fn runtime_preview_load(&mut self, project_dir: &Path) -> Result<(), String> {
        let report = self.validate();
        if !report.ok {
            return Err(report.message);
        }
        let path = story_runtime_save_path(project_dir);
        let text = fs::read_to_string(&path).map_err(|error| {
            format!(
                "Не удалось прочитать состояние рантайма '{}': {error}",
                path.display()
            )
        })?;
        let runtime = StoryRuntime::from_ogon_str(&self.document, &text)
            .map_err(|error| format!("Не удалось загрузить состояние рантайма: {error}"))?;
        let mut preview = StoryRuntimePreviewState {
            active: true,
            status: format!("Состояние рантайма загружено: {}", path.display()),
            ..StoryRuntimePreviewState::default()
        };
        push_runtime_log(&mut preview.log, "runtime: loaded".to_string());
        preview.runtime = Some(runtime);
        self.runtime_preview = preview;
        self.last_error = None;
        self.last_status = "Состояние рантайма загружено".to_string();
        Ok(())
    }

    pub fn preview_reset(&mut self) -> Result<(), String> {
        let scene_id = self
            .current_scene_id()
            .ok_or_else(|| "Сцена не выбрана".to_string())?;
        let dialogue = self
            .current_dialogue()
            .ok_or_else(|| "Диалог не выбран".to_string())?
            .clone();
        let graph = dialogue.graph.clone();
        let state = dialogue_state_from_variables(&self.document);
        let (session, events) = DialogueSession::new(graph, state)
            .map_err(|error| format!("Не удалось запустить предпросмотр диалога: {error}"))?;
        self.preview = StoryPreviewState::default();
        self.preview.scene_id = Some(scene_id);
        self.preview.dialogue_id = Some(dialogue.id);
        self.preview.log.push("Предпросмотр запущен".to_string());
        for ev in events {
            push_log(&mut self.preview.log, format!("event: {}", ev.name));
        }
        self.sync_preview_from_session(&session);
        self.preview_runtime = Some(StoryPreviewRuntime { session });
        Ok(())
    }
    pub fn preview_step(&mut self) -> Result<(), String> {
        if self.preview_runtime.is_none() {
            self.preview_reset()?;
            return Ok(());
        }
        let step = {
            let runtime = self
                .preview_runtime
                .as_mut()
                .ok_or_else(|| "Предпросмотр не инициализирован".to_string())?;
            runtime
                .session
                .advance_page()
                .map_err(|error| format!("Ошибка шага предпросмотра: {error}"))?
        };
        for ev in &step.events {
            push_log(&mut self.preview.log, format!("event: {}", ev.name));
        }
        match &step.outcome {
            threetone::dialogue::DialogueOutcome::Continue => {
                push_log(&mut self.preview.log, "шаг: продолжение".to_string());
            }
            threetone::dialogue::DialogueOutcome::WaitingForChoice => {
                push_log(&mut self.preview.log, "шаг: ожидание выбора".to_string());
            }
            threetone::dialogue::DialogueOutcome::Ended { node } => push_log(
                &mut self.preview.log,
                format!(
                    "шаг: конец (узел: {})",
                    node.clone().unwrap_or_else(|| "?".to_string())
                ),
            ),
        }
        let snapshot = self.preview_runtime.as_ref().map(|r| {
            (
                r.session.view().cloned(),
                r.session.node_id().map(str::to_string),
                r.session.is_ended(),
                r.session.is_awaiting_choice(),
                r.session.state().clone(),
            )
        });
        if let Some((view, node_id, ended, awaiting, state)) = snapshot {
            self.apply_preview_snapshot(view, node_id, ended, awaiting, &state);
        }
        Ok(())
    }
    pub fn preview_choose(&mut self, index: usize) -> Result<(), String> {
        if self.preview_runtime.is_none() {
            self.preview_reset()?;
        }
        let step = {
            let runtime = self
                .preview_runtime
                .as_mut()
                .ok_or_else(|| "Предпросмотр не инициализирован".to_string())?;
            runtime
                .session
                .select_choice(index)
                .map_err(|error| format!("Ошибка выбора в предпросмотре: {error}"))?
        };
        for ev in &step.events {
            push_log(&mut self.preview.log, format!("event: {}", ev.name));
        }
        match &step.outcome {
            threetone::dialogue::DialogueOutcome::Continue => {
                push_log(&mut self.preview.log, format!("выбор {index}: продолжение"));
            }
            threetone::dialogue::DialogueOutcome::WaitingForChoice => push_log(
                &mut self.preview.log,
                format!("выбор {index}: ожидание выбора"),
            ),
            threetone::dialogue::DialogueOutcome::Ended { node } => push_log(
                &mut self.preview.log,
                format!(
                    "выбор {index}: конец (узел: {})",
                    node.clone().unwrap_or_else(|| "?".to_string())
                ),
            ),
        }
        let snapshot = self.preview_runtime.as_ref().map(|r| {
            (
                r.session.view().cloned(),
                r.session.node_id().map(str::to_string),
                r.session.is_ended(),
                r.session.is_awaiting_choice(),
                r.session.state().clone(),
            )
        });
        if let Some((view, node_id, ended, awaiting, state)) = snapshot {
            self.apply_preview_snapshot(view, node_id, ended, awaiting, &state);
        }
        Ok(())
    }

    fn apply_preview_snapshot(
        &mut self,
        view: Option<threetone::dialogue::DialogueView>,
        node_id: Option<String>,
        ended: bool,
        awaiting: bool,
        state: &DialogueState,
    ) {
        self.preview.active_node_id = node_id;
        self.preview.ended = ended;
        self.preview.awaiting_choice = awaiting;
        if let Some(view) = view {
            self.preview.active_speaker = view.speaker;
            self.preview.active_text = view.text;
            self.preview.choices = view
                .choices
                .into_iter()
                .map(|choice| StoryPreviewChoice {
                    index: choice.index,
                    text: choice.text,
                    available: choice.available,
                })
                .collect();
        } else {
            self.preview.active_speaker.clear();
            self.preview.active_text.clear();
            self.preview.choices.clear();
        }
        self.preview.vars.clear();
        for (name, value) in state.vars() {
            self.preview.vars.insert(name.clone(), value.to_string());
        }
        for (name, value) in state.flags() {
            self.preview
                .vars
                .insert(format!("flag:{name}"), value.to_string());
        }
        for (name, value) in state.items() {
            self.preview
                .vars
                .insert(format!("item:{name}"), value.to_string());
        }
    }
    fn sync_preview_from_session(&mut self, session: &DialogueSession) {
        self.preview.active_node_id = session.node_id().map(str::to_string);
        self.preview.ended = session.is_ended();
        self.preview.awaiting_choice = session.is_awaiting_choice();
        if let Some(view) = session.view() {
            self.preview.active_speaker.clone_from(&view.speaker);
            self.preview.active_text.clone_from(&view.text);
            self.preview.choices = view
                .choices
                .iter()
                .map(|choice| StoryPreviewChoice {
                    index: choice.index,
                    text: choice.text.clone(),
                    available: choice.available,
                })
                .collect();
        } else {
            self.preview.active_speaker.clear();
            self.preview.active_text.clear();
            self.preview.choices.clear();
        }
        self.preview.vars.clear();
        for (name, value) in session.state().vars() {
            self.preview.vars.insert(name.clone(), value.to_string());
        }
        for (name, value) in session.state().flags() {
            self.preview
                .vars
                .insert(format!("flag:{name}"), value.to_string());
        }
        for (name, value) in session.state().items() {
            self.preview
                .vars
                .insert(format!("item:{name}"), value.to_string());
        }
    }
}

pub fn story_path(project_dir: &Path) -> PathBuf {
    project_dir.join("scripts").join("story.scenario.ogon")
}

pub fn story_runtime_save_path(project_dir: &Path) -> PathBuf {
    project_dir.join("saves").join("story_preview.ogon")
}

fn default_story_document() -> ScenarioDocument {
    let mut scenes = BTreeMap::new();
    scenes.insert(
        "scene_1".to_string(),
        ScenarioScene {
            id: "scene_1".to_string(),
            title: LocalizedText::new("Начальная сцена", "Starting scene"),
            summary: Some("Первая сцена истории".to_string()),
            location: None,
            objectives: vec![ScenarioObjective {
                id: "obj_1".to_string(),
                text: LocalizedText::new("Познакомиться с миром", "Learn the world"),
                condition: None,
                effects: Vec::new(),
            }],
            dialogues: vec![ScenarioDialogue {
                id: "dlg_1".to_string(),
                title: Some(LocalizedText::new("Вступление", "Intro")),
                graph: DialogueGraph {
                    version: 1,
                    start: Some("n_start".to_string()),
                    title: Some("Intro".to_string()),
                    nodes: vec![threetone::dialogue::DialogueNode {
                        id: "n_start".to_string(),
                        speaker: "Narrator".to_string(),
                        portrait: None,
                        lines: vec!["Добро пожаловать в историю.".to_string()],
                        next: None,
                        choices: Vec::new(),
                        on_enter: Vec::new(),
                    }],
                },
            }],
            notes: None,
            next_scenes: Vec::new(),
        },
    );
    let mut variables = BTreeMap::new();
    variables.insert(
        "reputation".to_string(),
        ScenarioVariable {
            kind: ScenarioVariableKind::Int,
            initial: ScenarioValue::Int(0),
            description: Some("Репутация игрока".to_string()),
        },
    );
    ScenarioDocument {
        version: SCENARIO_SCHEMA_VERSION,
        title: LocalizedText::new("Новый сценарий", "New scenario"),
        author: None,
        description: Some("Черновик сценария".to_string()),
        chapters: vec![ScenarioChapter {
            id: "chapter_1".to_string(),
            title: LocalizedText::new("Глава 1", "Chapter 1"),
            summary: Some("Начало".to_string()),
            scenes: vec!["scene_1".to_string()],
        }],
        scenes,
        variables,
        start_scene: Some("scene_1".to_string()),
    }
}

fn looks_like_json(text: &str) -> bool {
    let trimmed = text.trim_start();
    trimmed.starts_with('{') || trimmed.starts_with('[')
}

pub fn parse_story_ogon(text: &str, path: &Path) -> Result<ScenarioDocument, String> {
    if looks_like_json(text) {
        return Err(format!("Файл '{}' похож на JSON. Story использует только OGON (.scenario.ogon). Сохраните/экспортируйте сценарий в OGON.", path.display()));
    }
    ScenarioDocument::from_ogon_str(text).map_err(|error| {
        format!(
            "Не удалось разобрать сценарий OGON '{}': {error}",
            path.display()
        )
    })
}
pub fn serialize_story_ogon(document: &ScenarioDocument) -> Result<String, String> {
    document
        .validate()
        .map_err(|error| format!("Сценарий невалиден перед сохранением: {error}"))?;
    document
        .to_ogon_string()
        .map_err(|error| format!("Не удалось сериализовать сценарий в OGON: {error}"))
}
fn temp_sibling_path(path: &Path, counter: u64) -> Result<PathBuf, String> {
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("Некорректное имя файла сценария: '{}'", path.display()))?;
    Ok(path.with_file_name(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        counter
    )))
}
pub fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("Некорректный путь сценария: '{}'", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|error| format!("Не удалось создать папку '{}': {error}", parent.display()))?;
    let counter = STORY_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp = temp_sibling_path(path, counter)?;
    fs::write(&temp, text).map_err(|error| {
        format!(
            "Не удалось записать временный файл сценария '{}': {error}",
            temp.display()
        )
    })?;
    if let Err(error) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "Не удалось атомарно заменить файл сценария '{}': {error}",
            path.display()
        ));
    }
    Ok(())
}
fn push_runtime_log(log: &mut Vec<String>, line: String) {
    log.push(line);
    if log.len() > MAX_PREVIEW_LOG_LINES {
        let drain = log.len() - MAX_PREVIEW_LOG_LINES;
        log.drain(0..drain);
    }
}

pub fn scenario_value_display(value: &ScenarioValue) -> String {
    match value {
        ScenarioValue::Bool(value) => value.to_string(),
        ScenarioValue::Int(value) => value.to_string(),
        ScenarioValue::Text(value) => value.clone(),
    }
}

fn parse_runtime_variable_value(
    kind: ScenarioVariableKind,
    input: &str,
) -> Result<ScenarioValue, String> {
    let trimmed = input.trim();
    match kind {
        ScenarioVariableKind::Bool => match trimmed.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "да" => Ok(ScenarioValue::Bool(true)),
            "false" | "0" | "no" | "нет" => Ok(ScenarioValue::Bool(false)),
            _ => Err("ожидалось bool: true/false/1/0/да/нет".to_string()),
        },
        ScenarioVariableKind::Int => {
            let value = trimmed
                .parse::<i64>()
                .map_err(|_| "ожидалось целое число (int64)".to_string())?;
            Ok(ScenarioValue::Int(value))
        }
        ScenarioVariableKind::Text => {
            if trimmed.is_empty() {
                return Err("текстовое значение не должно быть пустым".to_string());
            }
            Ok(ScenarioValue::Text(trimmed.to_string()))
        }
    }
}

fn runtime_event_kind_name(kind: RuntimeEventKind) -> &'static str {
    match kind {
        RuntimeEventKind::SceneEntered => "scene",
        RuntimeEventKind::ObjectiveCompleted => "objective_completed",
        RuntimeEventKind::DialogueStarted => "dialogue_started",
        RuntimeEventKind::DialogueEnded => "dialogue_ended",
        RuntimeEventKind::EmittedEvent => "event",
        RuntimeEventKind::ExternalEvent => "external_event",
    }
}

fn push_log(log: &mut Vec<String>, line: String) {
    log.push(line);
    if log.len() > MAX_PREVIEW_LOG_LINES {
        let drain = log.len() - MAX_PREVIEW_LOG_LINES;
        log.drain(0..drain);
    }
}
fn dialogue_state_from_variables(document: &ScenarioDocument) -> DialogueState {
    let mut state = DialogueState::new();
    for (name, variable) in &document.variables {
        match &variable.initial {
            ScenarioValue::Bool(value) => {
                let _ = state.set_flag(name, *value);
            }
            ScenarioValue::Int(value) => {
                let _ = state.set_var(name, *value);
            }
            ScenarioValue::Text(_) => {}
        }
    }
    state
}
fn next_unique_id(prefix: &str, existing: impl Iterator<Item = impl AsRef<str>>) -> String {
    let set: BTreeSet<String> = existing.map(|s| s.as_ref().to_string()).collect();
    let mut index: u32 = 1;
    loop {
        let candidate = format!("{prefix}_{index}");
        if !set.contains(&candidate) {
            return candidate;
        }
        index = index.saturating_add(1);
        if index == u32::MAX {
            return format!("{prefix}_max");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "threetone_story_{name}_{}_{}",
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn story_ogon_roundtrip_and_atomic_save_load() {
        let dir = temp_dir("roundtrip");
        fs::create_dir_all(&dir).unwrap();
        let mut ws = StoryWorkspaceState::new(&dir);
        ws.document.title = LocalizedText::new("Тест", "Test");
        ws.document.description = Some("desc".to_string());
        ws.save_to_project(&dir).unwrap();
        let path = story_path(&dir);
        assert!(path.exists());
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("#!ogon version 1.0"));
        assert!(text.contains("format \"3tone.scenario\""));
        assert!(text.contains("schema \"1\""));
        let mut ws2 = StoryWorkspaceState::new(&dir);
        let loaded = ws2.load_from_project(&dir).unwrap();
        assert!(loaded);
        assert_eq!(ws2.document.title.ru, "Тест");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn story_rejects_json_and_broken_ogon_without_mutation() {
        let dir = temp_dir("reject");
        fs::create_dir_all(&dir).unwrap();
        let path = story_path(&dir);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "{\n  \"version\": 1\n}\n").unwrap();
        let mut ws = StoryWorkspaceState::new(&dir);
        let before = ws.document.clone();
        let err = ws.load_from_project(&dir).unwrap_err();
        assert!(err.contains("JSON"));
        assert_eq!(ws.document.title.ru, before.title.ru);
        fs::write(&path, "version = 999\nnot valid = [\n").unwrap();
        let err2 = ws.load_from_project(&dir).unwrap_err();
        assert!(!err2.is_empty());
        assert_eq!(ws.document.title.ru, before.title.ru);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn story_validation_and_preview_steps() {
        let mut ws = StoryWorkspaceState::new(Path::new("."));
        let mut next = ws.document.clone();
        let scene = next.scenes.get_mut("scene_1").unwrap();
        scene.dialogues[0].graph = DialogueGraph {
            version: 1,
            start: Some("n1".to_string()),
            title: Some("dlg".to_string()),
            nodes: vec![
                threetone::dialogue::DialogueNode {
                    id: "n1".to_string(),
                    speaker: "A".to_string(),
                    portrait: None,
                    lines: vec!["Hello".to_string()],
                    next: None,
                    choices: vec![
                        threetone::dialogue::DialogueChoice {
                            text: "Go".to_string(),
                            next: Some("n2".to_string()),
                            condition: None,
                            effects: vec![threetone::dialogue::DialogueEffect::SetVar {
                                name: "reputation".to_string(),
                                value: 1,
                            }],
                        },
                        threetone::dialogue::DialogueChoice {
                            text: "Stay".to_string(),
                            next: Some("n3".to_string()),
                            condition: Some(
                                threetone::dialogue::DialogueCondition::All(Vec::new()),
                            ),
                            effects: Vec::new(),
                        },
                    ],
                    on_enter: Vec::new(),
                },
                threetone::dialogue::DialogueNode {
                    id: "n2".to_string(),
                    speaker: "B".to_string(),
                    portrait: None,
                    lines: vec!["End2".to_string()],
                    next: None,
                    choices: Vec::new(),
                    on_enter: Vec::new(),
                },
                threetone::dialogue::DialogueNode {
                    id: "n3".to_string(),
                    speaker: "C".to_string(),
                    portrait: None,
                    lines: vec!["End3".to_string()],
                    next: None,
                    choices: Vec::new(),
                    on_enter: Vec::new(),
                },
            ],
        };
        ws.commit(next, "ok".to_string()).unwrap();
        let report = ws.validate();
        assert!(report.ok, "{}", report.message);
        ws.preview_reset().unwrap();
        assert_eq!(ws.preview.active_node_id.as_deref(), Some("n1"));
        assert!(ws.preview.awaiting_choice);
        assert_eq!(ws.preview.choices.len(), 2);
        ws.preview_choose(0).unwrap();
        assert_eq!(ws.preview.active_node_id.as_deref(), Some("n2"));
        assert!(ws.preview.vars.get("reputation").is_some());
    }

    #[test]
    fn story_rejects_invalid_edit_without_partial_mutation() {
        let mut ws = StoryWorkspaceState::new(Path::new("."));
        let before = ws.document.clone();
        let err = ws
            .set_scene_title("".to_string(), "".to_string())
            .unwrap_err();
        assert!(!err.is_empty());
        assert_eq!(
            ws.document.scenes.get("scene_1").unwrap().title.ru,
            before.scenes.get("scene_1").unwrap().title.ru
        );
    }

    #[test]
    fn story_runtime_preview_start_advance_objective_variable_and_dialogue() {
        let mut ws = StoryWorkspaceState::new(Path::new("."));
        let mut doc = ws.document.clone();
        let scene2 = threetone::scenario::ScenarioScene {
            id: "scene_2".to_string(),
            title: threetone::scenario::LocalizedText::new("Сцена 2", "Scene 2"),
            summary: None,
            location: None,
            objectives: vec![threetone::scenario::ScenarioObjective {
                id: "obj_2".to_string(),
                text: threetone::scenario::LocalizedText::new("Цель 2", "Objective 2"),
                condition: None,
                effects: Vec::new(),
            }],
            dialogues: vec![threetone::scenario::ScenarioDialogue {
                id: "dlg_2".to_string(),
                title: Some(threetone::scenario::LocalizedText::new(
                    "Диалог",
                    "Dialogue",
                )),
                graph: threetone::dialogue::DialogueGraph {
                    version: 1,
                    start: Some("n_start".to_string()),
                    title: Some("dlg_2".to_string()),
                    nodes: vec![
                        threetone::dialogue::DialogueNode {
                            id: "n_start".to_string(),
                            speaker: "NPC".to_string(),
                            portrait: None,
                            lines: vec!["Привет".to_string()],
                            next: None,
                            choices: vec![
                                threetone::dialogue::DialogueChoice {
                                    text: "Да".to_string(),
                                    next: Some("n_yes".to_string()),
                                    condition: None,
                                    effects: vec![threetone::dialogue::DialogueEffect::SetVar {
                                        name: "reputation".to_string(),
                                        value: 7,
                                    }],
                                },
                                threetone::dialogue::DialogueChoice {
                                    text: "Нет".to_string(),
                                    next: Some("n_no".to_string()),
                                    condition: None,
                                    effects: Vec::new(),
                                },
                            ],
                            on_enter: Vec::new(),
                        },
                        threetone::dialogue::DialogueNode {
                            id: "n_yes".to_string(),
                            speaker: "NPC".to_string(),
                            portrait: None,
                            lines: vec!["Ок".to_string()],
                            next: None,
                            choices: Vec::new(),
                            on_enter: Vec::new(),
                        },
                        threetone::dialogue::DialogueNode {
                            id: "n_no".to_string(),
                            speaker: "NPC".to_string(),
                            portrait: None,
                            lines: vec!["Нет".to_string()],
                            next: None,
                            choices: Vec::new(),
                            on_enter: Vec::new(),
                        },
                    ],
                },
            }],
            notes: None,
            next_scenes: Vec::new(),
        };
        doc.scenes.get_mut("scene_1").unwrap().next_scenes = vec!["scene_2".to_string()];
        doc.scenes.get_mut("scene_1").unwrap().dialogues = scene2.dialogues.clone();
        doc.scenes.insert("scene_2".to_string(), scene2);
        doc.chapters[0].scenes.push("scene_2".to_string());
        doc.validate().unwrap();
        ws.document = doc;
        ws.clamp_selection();

        ws.runtime_preview_start().unwrap();
        assert!(ws.runtime_preview.active);
        assert!(ws.runtime_preview.runtime.is_some());
        assert_eq!(
            ws.runtime_preview.runtime.as_ref().unwrap().current_scene(),
            "scene_1"
        );

        ws.runtime_preview.selected_variable = 0;
        ws.runtime_preview.variable_input = "5".to_string();
        ws.runtime_preview_set_variable().unwrap();
        let v = ws
            .runtime_preview
            .runtime
            .as_ref()
            .unwrap()
            .get_variable("reputation")
            .unwrap();
        assert_eq!(v, &threetone::scenario::ScenarioValue::Int(5));

        ws.runtime_preview.selected_dialogue = 0;
        ws.runtime_preview_start_dialogue().unwrap();
        assert!(ws
            .runtime_preview
            .runtime
            .as_ref()
            .unwrap()
            .active_dialogue()
            .is_some());
        ws.runtime_preview_choose_dialogue(0).unwrap();
        let v = ws
            .runtime_preview
            .runtime
            .as_ref()
            .unwrap()
            .get_variable("reputation")
            .unwrap();
        assert_eq!(v, &threetone::scenario::ScenarioValue::Int(7));
        let _ = ws.runtime_preview_advance_dialogue();

        ws.runtime_preview.selected_objective = 0;
        ws.runtime_preview_complete_objective().unwrap();
        let status = ws
            .runtime_preview
            .runtime
            .as_ref()
            .unwrap()
            .objective_status("scene_1", "obj_1")
            .unwrap();
        assert_eq!(
            status,
            threetone::scenario_runtime::ObjectiveStatus::Completed
        );

        ws.runtime_preview.selected_next_scene = 0;
        ws.runtime_preview_advance_scene().unwrap();
        assert_eq!(
            ws.runtime_preview.runtime.as_ref().unwrap().current_scene(),
            "scene_2"
        );
    }

    #[test]
    fn story_runtime_preview_errors_do_not_panic_or_mutate() {
        let mut ws = StoryWorkspaceState::new(Path::new("."));
        ws.document.start_scene = Some("missing".to_string());
        let before = ws.document.clone();
        let err = ws.runtime_preview_start().unwrap_err();
        assert!(!err.is_empty());
        assert!(!ws.runtime_preview.active);
        assert!(ws.runtime_preview.runtime.is_none());
        assert_eq!(ws.document, before);

        ws.reset_default();
        ws.document.scenes.get_mut("scene_1").unwrap().next_scenes = vec!["scene_2".to_string()];
        let scene2 = threetone::scenario::ScenarioScene {
            id: "scene_2".to_string(),
            title: threetone::scenario::LocalizedText::new("Сцена 2", "Scene 2"),
            summary: None,
            location: None,
            objectives: vec![],
            dialogues: vec![threetone::scenario::ScenarioDialogue {
                id: "dlg_2".to_string(),
                title: None,
                graph: threetone::dialogue::DialogueGraph {
                    version: 1,
                    start: Some("n_start".to_string()),
                    title: None,
                    nodes: vec![threetone::dialogue::DialogueNode {
                        id: "n_start".to_string(),
                        speaker: "NPC".to_string(),
                        portrait: None,
                        lines: vec!["Hi".to_string()],
                        next: None,
                        choices: vec![threetone::dialogue::DialogueChoice {
                            text: "A".to_string(),
                            next: None,
                            condition: None,
                            effects: Vec::new(),
                        }],
                        on_enter: Vec::new(),
                    }],
                },
            }],
            notes: None,
            next_scenes: Vec::new(),
        };
        ws.document.scenes.insert("scene_2".to_string(), scene2);
        ws.document.chapters[0].scenes.push("scene_2".to_string());
        ws.clamp_selection();
        ws.runtime_preview_start().unwrap();

        ws.runtime_preview.selected_dialogue = 0;
        ws.runtime_preview_start_dialogue().unwrap();
        let scene_before = ws
            .runtime_preview
            .runtime
            .as_ref()
            .unwrap()
            .current_scene()
            .to_string();
        let err = ws.runtime_preview_advance_scene().unwrap_err();
        assert!(!err.is_empty());
        let scene_after = ws
            .runtime_preview
            .runtime
            .as_ref()
            .unwrap()
            .current_scene()
            .to_string();
        assert_eq!(scene_before, scene_after);

        let err = ws.runtime_preview_choose_dialogue(99).unwrap_err();
        assert!(!err.is_empty());
        assert!(ws.runtime_preview.runtime.is_some());
    }
}
