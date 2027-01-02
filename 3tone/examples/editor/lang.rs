//! Compact localization layer for the editor and demo UI.
//!
//! Russian is the default and primary locale; English is available as an
//! optional secondary locale. Internal identifiers, OGON attribute keys,
//! persisted dock names, node kinds, parameter keys and file names stay
//! language-independent; only user-visible labels and messages pass through
//! this module.

/// Editor UI language (Russian by default, English optional).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Lang {
    /// Русский — основная локаль.
    #[default]
    Ru,
    /// English — optional secondary locale.
    En,
}

impl Lang {
    /// All supported locales in switch order.
    #[cfg(test)]
    pub const ALL: [Self; 2] = [Self::Ru, Self::En];

    /// Stable persisted locale code used in project OGON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ru => "ru",
            Self::En => "en",
        }
    }

    /// Parse a persisted locale code; unknown codes are rejected.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "ru" => Ok(Self::Ru),
            "en" => Ok(Self::En),
            other => Err(msg_unknown_lang(Lang::Ru, other)),
        }
    }

    /// Toggle between Russian and English.
    #[must_use]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Ru => Self::En,
            Self::En => Self::Ru,
        }
    }

    /// Static string table for this locale.
    #[must_use]
    pub fn s(self) -> &'static Strings {
        match self {
            Self::Ru => &RU,
            Self::En => &EN,
        }
    }
}

macro_rules! define_strings {
    ($($field:ident : ($ru:expr, $en:expr)),* $(,)?) => {
        /// Pair of localized string tables; every field has both locales filled.
        #[derive(Clone, Copy, Debug)]
        pub struct Strings {
            $(pub $field: &'static str,)*
        }
        static RU: Strings = Strings { $($field: $ru,)* };
        static EN: Strings = Strings { $($field: $en,)* };
        /// All localized string entries as `(key, ru, en)` in declaration order.
        pub(crate) const ALL_STRINGS: &[(&str, &str, &str)] = &[
            $((stringify!($field), $ru, $en),)*
        ];
    };
}

/// Returns all localized editor string entries as `(key, ru, en)` in declaration order.
///
/// This is the editor-side catalog source for Localization QA (T-327b).
#[must_use]
pub(crate) fn all_entries() -> &'static [(&'static str, &'static str, &'static str)] {
    ALL_STRINGS
}

define_strings! {
    // Window / toolbar / panels.
    panel_viewport: ("Вьюпорт", "Viewport"),
    panel_node_graph: ("Граф узлов", "Node Graph"),
    panel_inspector: ("Инспектор", "Inspector"),
    panel_console: ("Консоль", "Console"),
    panel_content: ("Ресурсы", "Content"),
    panel_profiler: ("Профайлер", "Profiler"),
    panel_location: ("Локация", "Location"),
    panel_rigging: ("Риггинг", "Rigging"),
    panel_story: ("Сюжет", "Story"),
    panel_dcc: ("DCC / Модель", "DCC / Model"),
    panel_animation: ("Анимация", "Animation"),
    panel_materials: ("Материалы", "Materials"),
    panel_outliner: ("Сцена", "Outliner"),
    panel_timeline_log: ("Таймлайн-Лог", "Timeline-Log"),
    panel_fallback: ("панель", "panel"),
    toggle_viewport: ("Вид", "View"),
    toggle_node_graph: ("Граф", "Graph"),
    toggle_inspector: ("Инсп", "Insp"),
    toggle_console: ("Конс", "Cons"),
    toggle_content: ("Рес", "Cont"),
    toggle_profiler: ("Проф", "Prof"),
    toggle_location: ("Лок", "Loc"),
    toggle_rigging: ("Риг", "Rig"),
    toggle_story: ("Сюжет", "Story"),
    toggle_dcc: ("DCC", "DCC"),
    toggle_animation: ("Аним", "Anim"),
    toggle_materials: ("Мат", "Mat"),
    toggle_outliner: ("Сцена", "Scene"),
    toggle_timeline_log: ("Лог", "Log"),
    ws_world: ("Мир", "World"),
    ws_nodes: ("Узлы", "Nodes"),
    ws_location: ("Локация", "Location"),
    ws_rigging: ("Риггинг", "Rigging"),
    ws_model: ("Модель", "Model"),
    ws_assets: ("Ассеты", "Assets"),
    ws_diagnostics: ("Диагностика", "Diagnostics"),
    ws_animation: ("Анимация", "Animation"),
    ws_tip_world: ("Сцена, иерархия и Transform", "Scene, hierarchy and transform"),
    ws_tip_nodes: ("Граф узлов и параметры", "Node graph and parameters"),
    ws_tip_location: ("NativeScene и окружение", "NativeScene and environment"),
    ws_tip_rigging: ("Риггинг и анимация", "Rigging and animation"),
    ws_tip_model: ("GA-DCC: примитивы, меш-редактирование, экспорт", "GA-DCC: primitives, mesh editing, export"),
    ws_tip_assets: ("Браузер ресурсов и инспектор", "Asset browser and inspector"),
    ws_tip_diagnostics: ("Консоль, профайлер и ошибки", "Console, profiler and errors"),
    ws_tip_animation: ("Клипы, треки, ключи и таймлайн", "Clips, tracks, keys and timeline"),
    tb_project: ("Проект", "Project"),
    tb_search: ("Поиск", "Search"),
    tb_commands: ("Команды", "Commands"),
    tb_session: ("Сессия", "Session"),
    menu_reset_layout: ("Сбросить раскладку", "Reset layout"),
    search_placeholder: ("Поиск по проекту…", "Search project…"),
    search_no_results: ("Ничего не найдено", "No matches"),
    search_header: ("Результаты поиска", "Search results"),
    search_category_workspace: ("Пространство", "Workspace"),
    search_category_command: ("Команда", "Command"),
    search_category_panel: ("Панель", "Panel"),
    search_category_scene: ("Сцена", "Scene"),
    search_category_node: ("Узел", "Node"),
    search_category_content: ("Ресурс", "Content"),
    search_category_joint: ("Сустав", "Joint"),
    tooltip_project: ("Проект (OGON): файл и основные действия", "Project (OGON): file and primary actions"),
    tooltip_run: ("Запуск / стоп графа (F5)", "Run / stop graph (F5)"),
    tooltip_search: ("Поиск по проекту (Ctrl+F)", "Search project (Ctrl+F)"),
    tooltip_commands: ("Команды и панели", "Commands and panels"),
    tooltip_session: (
        "LAN-сессия: создать, найти хосты, подключиться, остановить",
        "LAN session: create, find hosts, connect, stop"
    ),
    cmd_new: ("Создать", "New"),
    cmd_open: ("Открыть", "Open"),
    cmd_save: ("Сохранить", "Save"),
    cmd_save_as: ("Сохранить как…", "Save As…"),
    cmd_projects: ("Проекты…", "Projects…"),
    pm_title: ("Менеджер проектов", "Project Manager"),
    pm_tab_new: ("Новый проект", "New Project"),
    pm_tab_open: ("Открыть проект", "Open Project"),
    pm_tab_save_as: ("Сохранить как", "Save As"),
    pm_close: ("Закрыть", "Close"),
    pm_up: ("Вверх", "Up"),
    pm_home: ("Домашняя", "Home"),
    pm_documents: ("Документы", "Documents"),
    pm_desktop: ("Рабочий стол", "Desktop"),
    pm_current: ("Текущая", "Current"),
    pm_drives: ("Диски", "Drives"),
    pm_create_project: ("Создать проект", "Create Project"),
    pm_create_here: ("Создать в пустой папке", "Create in Empty Folder"),
    pm_open_project: ("Открыть проект", "Open Project"),
    pm_save_here: ("Сохранить здесь", "Save Here"),
    pm_recent_header: ("Недавние проекты", "Recent Projects"),
    pm_recent_empty: ("Нет недавних проектов", "No recent projects"),
    pm_no_dirs: ("Папок нет", "No folders"),
    pm_project_tag: ("проект", "project"),
    pm_browser_header: ("Папки", "Folders"),
    pm_scroll_up: ("Выше", "Up"),
    pm_scroll_down: ("Ниже", "Down"),
    cmd_undo: ("Отменить", "Undo"),
    cmd_redo: ("Повторить", "Redo"),
    cmd_validate: ("Проверить", "Validate"),
    cmd_run: ("Запуск", "Run"),
    cmd_stop: ("Стоп", "Stop"),
    cmd_pause: ("Пауза", "Pause"),
    cmd_resume: ("Продолжить", "Resume"),
    cmd_step: ("Шаг", "Step"),
    cmd_theme: ("Тема", "Theme"),
    cmd_quit: ("Выход", "Quit"),
    tooltip_save: ("Сохранить проект (Ctrl+S)", "Save project (Ctrl+S)"),
    tooltip_undo: ("Отменить (Ctrl+Z)", "Undo (Ctrl+Z)"),
    tooltip_redo: ("Повторить (Ctrl+Y)", "Redo (Ctrl+Y)"),
    tooltip_lang: ("Переключить язык RU/EN", "Switch language RU/EN"),
    menu_panels: ("Панели", "Panels"),
    bottom_collapse_tip: ("Свернуть нижнюю панель", "Collapse bottom panel"),
    bottom_expand_tip: ("Развернуть нижнюю панель", "Expand bottom panel"),
    lang_button_ru: ("Язык: РУС", "Lang: RUS"),
    lang_button_en: ("Язык: ENG", "Lang: ENG"),
    theme_dark: ("Тёмная", "Dark"),
    theme_light: ("Светлая", "Light"),
    report_auto: ("Авто", "Auto"),
    report_validate: ("Проверка", "Validate"),
    report_run: ("Запуск", "Run"),
    status_ready: ("готов", "ready"),
    status_new_project: ("новый проект", "new project"),
    status_graph_error: ("ошибка графа", "graph error"),
    status_stopped: ("остановлено", "stopped"),
    status_paused: ("пауза", "paused"),
    status_running: ("выполняется", "running"),
    status_cancelled: ("отменено", "cancelled"),
    status_link_drag_cancelled: ("перетаскивание связи отменено", "link drag cancelled"),
    status_save_failed: ("ошибка сохранения", "save failed"),
    status_load_failed: ("ошибка загрузки", "load failed"),
    status_3d_unavailable: ("3D-вьюпорт недоступен", "3D viewport unavailable"),
    status_ui_unavailable: ("UI недоступен", "UI unavailable"),
    status_history_undo: ("отмена", "undo"),
    status_history_redo: ("повтор", "redo"),
    err_history_undo: ("ошибка отмены действия", "undo failed"),
    err_history_redo: ("ошибка повтора действия", "redo failed"),
    err_history_operation: ("ошибка записи в историю команд", "history record failed"),
    err_session_action: ("ошибка действия сессии", "session action failed"),
    default_summary: ("ещё не выполнялось", "not executed yet"),
    content_dir_none: ("(нет)", "(none)"),
    default_project_name: (
        "3tone_editor_project.ogon",
        "3tone_editor_project.ogon"
    ),

    // Node titles, ports, types and parameter labels.
    node_number: ("Константа (число)", "Number"),
    node_color: ("Константа (вектор)", "Color"),
    node_gain: ("Усиление", "Gain"),
    node_checker: ("Шахматная текстура", "Checker"),
    node_noise: ("Шум", "Noise"),
    node_output: ("Вывод сцены", "Output"),
    port_input: ("вход", "input"),
    port_output: ("выход", "output"),
    port_value: ("значение", "value"),
    port_texture: ("текстура", "texture"),
    port_speed: ("скорость", "speed"),
    port_brightness: ("яркость", "brightness"),
    port_tint: ("оттенок", "tint"),
    port_summary: ("сводка", "summary"),
    type_number: ("число", "number"),
    type_integer: ("целое", "integer"),
    type_vec3: ("вектор", "vec3"),
    type_bool: ("логический", "bool"),
    type_texture: ("текстура", "texture"),
    type_text: ("текст", "text"),
    param_value: ("значение", "value"),
    param_gain: ("усиление", "gain"),
    param_width: ("ширина", "width"),
    param_height: ("высота", "height"),
    param_cells_x: ("ячеек по X", "cells X"),
    param_cells_y: ("ячеек по Y", "cells Y"),
    param_seed: ("зерно", "seed"),
    param_octaves: ("октавы", "octaves"),
    param_scale: ("масштаб", "scale"),
    param_persistence: ("затухание", "persistence"),
    param_visible: ("видимость", "visible"),
    param_label: ("подпись", "label"),

    // Console levels.
    log_info: ("ИНФО", "INFO"),
    log_warn: ("ВНИМ", "WARN"),
    log_error: ("ОШИБ", "ERR "),

    // Built-in content browser assets.
    builtin_checker_name: ("Шахматная текстура", "CheckerTexture"),
    builtin_noise_name: ("Текстура шума", "NoiseTexture"),
    builtin_cube_name: ("Куб", "Cube"),
    builtin_sphere_name: ("Сфера", "Sphere"),
    builtin_quad_name: ("Квад", "Quad"),
    builtin_material_name: ("Материал по умолчанию", "DefaultMaterial"),
    builtin_example_graph_name: ("Пример графа", "ExampleGraph"),
    builtin_dock_layout_name: ("Раскладка по умолчанию", "DefaultDockLayout"),
    builtin_checker_detail: (
        "процедурная текстура 64x64 (ядро CheckerTexture)",
        "procedural texture 64x64 (CheckerTexture kernel)"
    ),
    builtin_noise_detail: (
        "процедурная текстура 64x64 (ядро NoiseTexture)",
        "procedural texture 64x64 (NoiseTexture kernel)"
    ),
    builtin_cube_detail: (
        "процедурная сетка, 24 вершины / 36 индексов",
        "procedural mesh, 24 vertices / 36 indices"
    ),
    builtin_sphere_detail: (
        "процедурная сетка, UV-сфера 16x10",
        "procedural mesh, UV sphere 16x10"
    ),
    builtin_quad_detail: (
        "процедурная сетка, 4 вершины / 6 индексов",
        "procedural mesh, 4 vertices / 6 indices"
    ),
    builtin_material_detail: (
        "освещённый материал, альбедо задаётся оттенком графа",
        "lit material, albedo driven by graph tint"
    ),
    builtin_example_graph_detail: (
        "пример графа узлов: 8 узлов / 6 связей",
        "sample node graph with 8 nodes / 6 links"
    ),
    builtin_dock_layout_detail: (
        "пресет раскладки редактора по умолчанию",
        "default editor dock layout preset"
    ),

    // Content kinds (row tags and inspector names).
    kind_tag_texture: ("ТЕК", "TEX"),
    kind_tag_mesh: ("СЕТ", "MESH"),
    kind_tag_material: ("МАТ", "MAT"),
    kind_tag_graph: ("ГРАФ", "GRAPH"),
    kind_tag_layout: ("РАСКЛ", "LAYOUT"),
    kind_tag_image: ("ИЗО", "IMG"),
    kind_tag_font: ("ШРИФТ", "FONT"),
    kind_tag_data: ("ДАНН", "DATA"),
    kind_tag_file: ("ФАЙЛ", "FILE"),
    kind_tag_folder: ("ПАПКА", "DIR"),
    kind_texture: ("текстура", "texture"),
    kind_mesh: ("сетка", "mesh"),
    kind_material: ("материал", "material"),
    kind_graph: ("граф", "graph"),
    kind_layout: ("раскладка", "layout"),
    kind_image: ("изображение", "image file"),
    kind_font: ("шрифт", "font file"),
    kind_data: ("данные", "data file"),
    kind_file: ("файл", "file"),
    kind_folder: ("папка", "folder"),

    // Mesh shapes and texture previews.
    mesh_cube: ("куб", "cube"),
    mesh_sphere: ("сфера", "sphere"),
    mesh_quad: ("квад", "quad"),
    preview_graph: ("граф", "graph"),
    preview_checker: ("шахматная", "checker"),
    preview_noise: ("шум", "noise"),

    // Viewport overlay.
    viewport_unavailable: ("3D-вьюпорт недоступен", "3D Viewport unavailable"),
    viewport_camera_short: (
        "ЛКМ выбор · ПКМ орбита · Shift+ПКМ/СКМ панорама · колесо · F фокус · Home сброс",
        "LMB select · RMB orbit · Shift+RMB/MMB pan · wheel · F focus · Home reset"
    ),
    viewport_scene: ("Сцена", "Scene"),
    viewport_mode_sandbox: ("Песочница", "Sandbox"),
    viewport_mode_location: ("Локация", "Location"),
    viewport_mode_world: ("Мир", "World"),
    viewport_tool_select: ("Выбор", "Select"),
    viewport_tool_move: ("Переместить", "Move"),
    viewport_tool_rotate: ("Повернуть", "Rotate"),
    viewport_tool_scale: ("Масштаб", "Scale"),
    viewport_space_local: ("Локально", "Local"),
    viewport_space_world: ("Мир", "World"),
    viewport_snap: ("Привязка", "Snap"),
    viewport_reset_camera: ("Сброс", "Reset"),
    viewport_tooltip_tool: (
        "Инструмент: Q выбор, W переместить, E повернуть, R масштаб",
        "Tool: Q select, W move, E rotate, R scale"
    ),
    viewport_tooltip_space: (
        "Система координат (L — переключить)",
        "Transform space (L toggles)"
    ),
    viewport_tooltip_snap: (
        "Привязка к сетке (шаг 0.25; Ctrl — удерживать)",
        "Snap to grid (0.25 step; hold Ctrl)"
    ),
    viewport_tooltip_reset: ("Сбросить камеру (Home)", "Reset camera (Home)"),
    viewport_no_selection: ("нет выбора", "no selection"),
    viewport_uniform_scale_note: (
        "Масштаб равномерный: NativeScene хранит rigid Motor + KitParams.scale",
        "Scale is uniform: NativeScene stores a rigid Motor + KitParams.scale"
    ),
    viewport_uniform_short: ("равномерный", "uniform"),
    viewport_drag_hint: (
        "перетащите ось/кольцо; Esc — отмена",
        "drag an axis/ring; Esc cancels"
    ),
    viewport_mesh: ("сетка", "mesh"),
    viewport_tex: ("текстура", "tex"),
    viewport_speed: ("скорость", "speed"),
    viewport_visible: ("видимость", "visible"),
    viewport_phase: ("фаза", "phase"),
    viewport_yes: ("да", "yes"),
    viewport_no: ("нет", "no"),
    location_title: ("Локация / Environment kit", "Location / Environment kit"),
    location_toggle_on: ("Показать локацию", "Show location"),
    location_toggle_off: ("Скрыть локацию", "Hide location"),
    location_generate: ("Сгенерировать", "Generate"),
    location_save: ("Сохранить OGON", "Save OGON"),
    location_load: ("Загрузить сцену", "Load scene"),
    location_preset: ("Пресет", "Preset"),
    location_seed: ("seed", "seed"),
    location_object: ("Объект", "Object"),
    location_prev: ("Пред.", "Prev"),
    location_next: ("След.", "Next"),
    location_scale: ("масштаб", "scale"),
    location_moss: ("мох", "moss"),
    location_glow: ("свечение", "glow"),
    location_variant: ("вариант", "variant"),
    location_materials: ("материалов", "materials"),
    location_objects: ("объектов", "objects"),
    location_active_tag: ("локация активна", "location active"),
    location_inactive_tag: ("локация выключена", "location off"),
    location_collider: ("коллайдер", "collider"),
    location_layer: ("слой", "layer"),
    location_no_scene: ("локация не сгенерирована", "location not generated"),
    story_title: ("Сценарий", "Story"),
    story_new: ("Новый", "New"),
    story_open: ("Открыть", "Open"),
    story_save: ("Сохранить", "Save"),
    story_validate: ("Проверить", "Validate"),
    story_preview: ("Предпросмотр", "Preview"),
    story_chapters: ("Главы", "Chapters"),
    story_scenes: ("Сцены", "Scenes"),
    story_objectives: ("Цели", "Objectives"),
    story_dialogues: ("Диалоги", "Dialogues"),
    story_nodes: ("Узлы", "Nodes"),
    story_choices: ("Выборы", "Choices"),
    story_step: ("Шаг", "Step"),
    story_runtime: ("Runtime / Play", "Runtime / Play"),
    story_runtime_start: ("Старт", "Start"),
    story_runtime_stop: ("Стоп", "Stop"),
    story_runtime_reset: ("Сброс", "Reset"),
    story_runtime_advance: ("Далее (сцена)", "Advance (scene)"),
    story_runtime_complete: ("Завершить цель", "Complete objective"),
    story_runtime_active: ("Активна", "Active"),
    story_runtime_fail: ("Провал", "Failed"),
    story_runtime_pending: ("Ожидание", "Pending"),
    story_runtime_set_var: ("Задать", "Set"),
    story_runtime_start_dialogue: ("Запуск диалога", "Start dialogue"),
    story_runtime_dialogue_step: ("Шаг диалога", "Dialogue step"),
    story_runtime_save_state: ("Сохранить state", "Save state"),
    story_runtime_load_state: ("Загрузить state", "Load state"),
    story_runtime_state: ("Состояние", "State"),
    story_runtime_log: ("Журнал", "Log"),
    story_runtime_vars: ("Переменные", "Variables"),
    story_runtime_no_active: ("runtime не запущен", "runtime not started"),
    story_runtime_dialogue: ("Диалог runtime", "Runtime dialogue"),


    // DCC / Model workspace.
    dcc_title: ("DCC / Модель", "DCC / Model"),
    dcc_primitive: ("Примитив", "Primitive"),
    dcc_create: ("Создать", "Create"),
    dcc_add: ("Добавить", "Add"),
    dcc_extrude: ("Выдавить", "Extrude"),
    dcc_inset: ("Вставка", "Inset"),
    dcc_bevel: ("Фаска", "Bevel"),
    dcc_loop_cut: ("Loop cut", "Loop cut"),
    dcc_weld: ("Сварить", "Weld"),
    dcc_flip: ("Развернуть", "Flip"),
    dcc_normals: ("Нормали", "Normals"),
    dcc_undo: ("Отмена", "Undo"),
    dcc_redo: ("Повтор", "Redo"),
    dcc_validate: ("Проверить", "Validate"),
    dcc_save: ("Сохранить", "Save"),
    dcc_open: ("Открыть", "Open"),
    dcc_stats: ("Статистика", "Stats"),
    dcc_vertices: ("вершины", "vertices"),
    dcc_edges: ("рёбра", "edges"),
    dcc_faces: ("грани", "faces"),
    dcc_bounds: ("границы", "bounds"),
    dcc_centroid: ("центр", "centroid"),
    dcc_no_mesh: ("меш не создан", "no mesh"),
    dcc_preview: ("Предпросмотр", "Preview"),
    dcc_ready: ("готово", "ready"),
    dcc_uv_title: ("UV / Текстура", "UV / Texture"),
    dcc_uv_projection: ("Проекция", "Projection"),
    dcc_uv_axis: ("Ось", "Axis"),
    dcc_uv_project: ("Нанести UV", "Project UV"),
    dcc_uv_validate: ("Проверить UV", "Validate UV"),
    dcc_uv_pack: ("Упаковать UV", "Pack UV"),
    dcc_bake: ("Запечь", "Bake"),
    dcc_bake_source: ("Источник", "Source"),
    dcc_bake_size: ("Размер", "Size"),
    dcc_bake_padding: ("Отступ", "Padding"),
    dcc_bake_checker: ("Шахматка", "Checker"),
    dcc_bake_gradient_u: ("Градиент U", "Gradient U"),
    dcc_bake_gradient_v: ("Градиент V", "Gradient V"),
    dcc_bake_face: ("Палитра граней", "Face palette"),
    dcc_bake_constant: ("Цвет", "Constant"),
    dcc_rig_title: ("Риг / Скин", "Rig / Skin"),
    dcc_rig_bind: ("Привязать", "Bind"),
    dcc_rig_bind_demo: ("Демо-скелет", "Demo skeleton"),
    dcc_rig_reset: ("Сброс позы", "Reset pose"),
    dcc_rig_joint: ("Сустав", "Joint"),
    dcc_rig_angle: ("Угол", "Angle"),
    dcc_rig_axis: ("Ось", "Axis"),
    dcc_rig_mode: ("Режим", "Mode"),
    dcc_rig_lbs: ("LBS", "LBS"),
    dcc_rig_dqs: ("DQS", "DQS"),
    dcc_rig_no_skeleton: ("нет скелета", "no skeleton"),
    dcc_rig_save: ("Сохранить риг", "Save rig"),
    dcc_rig_load: ("Загрузить риг", "Load rig"),
    dcc_rig_ik_chain: ("Цепь IK", "IK chain"),
    dcc_rig_ik_target: ("Цель IK", "IK target"),
    dcc_rig_ik_solve: ("Решить IK", "Solve IK"),
    dcc_rig_ik_reset: ("Сброс IK/позы", "Reset IK/pose"),
    dcc_uv_planar: ("Planar", "Planar"),
    dcc_uv_box: ("Box", "Box"),
    dcc_uv_cyl: ("Cyl", "Cyl"),
    dcc_uv_sph: ("Sph", "Sph"),
    anim_title: ("Анимация", "Animation"),
    anim_clip: ("Клип", "Clip"),
    anim_duration: ("Длительность", "Duration"),
    anim_loop: ("Цикл", "Loop"),
    anim_play: ("Играть", "Play"),
    anim_pause: ("Пауза", "Pause"),
    anim_stop: ("Стоп", "Stop"),
    anim_add_track: ("+Дорожка", "+Track"),
    anim_add_scalar: ("+Скаляр", "+Scalar"),
    anim_remove_track: ("-Дорожка", "-Track"),
    anim_add_key: ("+Ключ", "+Key"),
    anim_remove_key: ("-Ключ", "-Key"),
    anim_add_event: ("+Событие", "+Event"),
    anim_remove_event: ("-Событие", "-Event"),
    anim_save: ("Сохранить", "Save"),
    anim_load: ("Загрузить", "Load"),
    anim_tracks: ("Дорожки", "Tracks"),
    anim_keys: ("Ключи", "Keys"),
    anim_events: ("События", "Events"),
    anim_timeline: ("Таймлайн", "Timeline"),
    anim_preview: ("Предпросмотр", "Preview"),
    anim_track_motor: ("мотор", "motor"),
    anim_track_scalar: ("скаляр", "scalar"),
    anim_speed: ("Скорость", "Speed"),
    anim_playhead: ("Время", "Time"),
    anim_status_ready: ("Анимация готова", "Animation ready"),
    anim_status_new_default: ("Файл анимации не найден, создан новый клип", "Animation file not found, created a new clip"),
    anim_status_track_added: ("Дорожка добавлена", "Track added"),
    anim_status_track_removed: ("Дорожка удалена", "Track removed"),
    anim_status_key_added: ("Ключ добавлен", "Key added"),
    anim_status_key_removed: ("Ключ удалён", "Key removed"),
    anim_status_event_added: ("Событие добавлено", "Event added"),
    anim_status_event_removed: ("Событие удалено", "Event removed"),
    anim_err_no_track: ("Нет выбранной дорожки", "No track selected"),
    anim_err_no_key: ("Нет выбранного ключа", "No key selected"),
    anim_err_no_event: ("Событие не выбрано", "No event selected"),
    anim_err_duplicate_key_time: ("Ключ в это время уже существует", "A key at this time already exists"),
    anim_err_last_key: ("Нельзя удалить последний ключ", "Cannot remove the last key"),
    anim_err_invalid_time: ("Некорректное время ключа", "Invalid key time"),
    anim_err_invalid_value: ("Некорректное значение ключа", "Invalid key value"),
    anim_status_key_duplicated: ("Ключ дублирован", "Key duplicated"),
    anim_status_interp_changed: ("Интерполяция изменена", "Interpolation changed"),
    anim_status_key_time_changed: ("Время ключа изменено", "Key time changed"),
    anim_status_value_changed: ("Значение ключа изменено", "Key value changed"),
    anim_status_jump_key: ("Переход к ключу", "Jumped to key"),
    anim_status_jump_event: ("Переход к событию", "Jumped to event"),
    anim_duplicate_key: ("Дубл.", "Dup"),
    anim_interp: ("Интерп.", "Interp"),
    anim_prev_key: ("<Ключ", "<Key"),
    anim_next_key: ("Ключ>", "Key>"),
    anim_prev_event: ("<Событие", "<Event"),
    anim_next_event: ("Событие>", "Event>"),
    anim_jump_start: ("Начало", "Start"),
    anim_jump_end: ("Конец", "End"),
    anim_frame_prev: ("-Кадр", "-Frame"),
    anim_frame_next: ("+Кадр", "+Frame"),
    anim_time_minus: ("t-", "t-"),
    anim_time_plus: ("t+", "t+"),
    anim_value_minus: ("v-", "v-"),
    anim_value_plus: ("v+", "v+"),
    dcc_primitive_box: ("Куб", "Box"),
    dcc_primitive_plane: ("Плоскость", "Plane"),
    dcc_primitive_cylinder: ("Цилиндр", "Cylinder"),
    dcc_primitive_sphere: ("Сфера", "Sphere"),
    dcc_primitive_torus: ("Тор", "Torus"),

    // Asset browser / manifest (T-317b).
    assets_title: ("Манифест ассетов", "Asset manifest"),
    assets_refresh: ("Сканировать", "Refresh"),
    assets_validate: ("Проверить", "Validate"),
    assets_save: ("Сохранить манифест", "Save manifest"),
    assets_reimport: ("План реимпорта", "Reimport plan"),
    assets_import: ("Импорт", "Import"),
    assets_take_source: ("Взять из Content", "Use content file"),
    assets_clear_source: ("Очистить", "Clear"),
    assets_overwrite: ("Перезапись", "Overwrite"),
    assets_entries: ("записей", "entries"),
    assets_bytes: ("байт", "bytes"),
    assets_none: ("не выбран", "none"),
    assets_status: ("статус", "status"),
    assets_source: ("источник", "source"),
    assets_manifest_path: ("манифест", "manifest"),
    assets_deps: ("завис.", "deps"),
    assets_hash: ("хеш", "hash"),
    assets_kind: ("тип", "kind"),
    assets_path: ("путь", "path"),
    assets_size: ("размер", "size"),
    assets_id: ("id", "id"),
    assets_imported_from: ("импорт из", "imported from"),
    assets_no_source: ("источник импорта не задан", "import source is not set"),
    assets_plan_changed: ("изменено", "changed"),
    assets_plan_missing: ("отсутствует", "missing"),
    assets_plan_added: ("добавлено", "added"),
    assets_plan_uptodate: ("актуально", "up to date"),
    // Materials panel (T-318b).
    materials_title: ("Материалы", "Materials"),
    materials_new: ("Новый", "New"),
    materials_save: ("Сохранить", "Save"),
    materials_load: ("Загрузить", "Load"),
    materials_delete: ("Удалить", "Delete"),
    materials_duplicate: ("Дублировать", "Duplicate"),
    materials_validate: ("Проверить", "Validate"),
    materials_name: ("Имя", "Name"),
    materials_emissive: ("Эмиссия RGB", "Emissive RGB"),
    materials_texture: ("Текстура", "Texture"),
    materials_add_texture: ("+Текстура", "+Texture"),
    materials_remove_texture: ("-Текстура", "-Texture"),
    materials_params: ("Параметры", "Parameters"),
    materials_add_param: ("+Параметр", "+Param"),
    materials_remove_param: ("-Параметр", "-Param"),
    materials_status: ("Статус", "Status"),
    materials_none: ("Материал не выбран", "No material selected"),
    materials_files: ("Файлы .ogon", ".ogon files"),
    materials_rename: ("Переименовать", "Rename"),
    materials_apply_pbr: ("Применить PBR", "Apply PBR"),
    materials_albedo_swatch: ("Альбедо", "Albedo"),
    materials_emissive_swatch: ("Эмиссия", "Emissive"),
    materials_pbr: ("PBR", "PBR"),
    materials_param_name: ("Имя параметра", "Param name"),
    // LAN location session (T-288 / T-289).
    menu_session_host: ("Сессия: создать (LAN)", "Session: create (LAN)"),
    menu_session_stop: ("Сессия: остановить", "Session: stop"),
    menu_session_panel: ("Сессия: подключение…", "Session: connect…"),
    session_default_host_name: ("Хост", "Host"),
    session_default_client_name: ("Гость", "Guest"),
    session_host_only: (
        "доступно только хосту сессии",
        "available only to the session host"
    ),
    session_firewall_hint: (
        "LAN: откройте UDP-порт в брандмауэре Windows и проверьте один Wi-Fi/Ethernet сегмент",
        "LAN: allow the UDP port in Windows Firewall and stay on one Wi-Fi/Ethernet segment"
    ),
    session_lan_ip_unknown: (
        "LAN IP не определён; используйте адрес этой машины вручную",
        "LAN IP not detected; use this machine's address manually"
    ),
    session_lan_ip_unknown_short: ("LAN IP ?", "LAN IP ?"),
    session_panel_title: ("Сессия (LAN)", "Session (LAN)"),
    session_close: ("Закрыть", "Close"),
    session_btn_create: ("Создать сессию (LAN)", "Create session (LAN)"),
    session_btn_find: ("Найти хосты в LAN", "Find hosts in LAN"),
    session_btn_connect: ("Подключиться", "Connect"),
    session_btn_stop: ("Остановить сессию", "Stop session"),
    session_hosts_header: ("Найденные хосты", "Discovered hosts"),
    session_hosts_empty: (
        "Хосты в LAN не найдены — поиск выполняется…",
        "No LAN hosts found — searching…"
    ),
    session_listening_off: ("поиск в LAN не запущен", "LAN discovery is off"),
    session_peers_header: ("Участники", "Peers"),
    session_leases_header: ("Аренды", "Leases"),
    session_lease_none: ("активных аренд нет", "no active leases"),
    session_peer_workspace: ("пространство", "workspace"),
    session_peer_selected: ("выбран", "selected"),
    session_peer_none: ("нет выбора", "no selection"),
    session_role_host: ("хост", "host"),
    session_role_editor: ("редактор", "editor"),
    session_role_viewer: ("наблюдатель", "viewer"),
    session_role_self: ("вы", "you"),
    session_guest_host_only_hint: (
        "Генерация и сохранение сцены, создание сессии — только у хоста",
        "Scene generation/saving and creating a session are host-only"
    ),
    session_announce_off: ("LAN-анонс выключен", "LAN announce is off"),
    session_audit_header: ("Аудит / история", "Audit / history"),
    session_audit_empty: ("Событий пока нет", "No events yet"),
    session_review_header: ("Ревью / комментарии", "Review / comments"),
    session_review_empty: ("Комментариев пока нет", "No comments yet"),
    session_review_add: ("Добавить", "Add"),
    session_review_resolve: ("Решено", "Resolve"),
    session_review_reopen: ("Открыть заново", "Reopen"),
    session_review_delete: ("Удалить", "Delete"),
    session_review_input: ("Комментарий", "Comment"),
    session_review_empty_text: ("Комментарий пустой", "Comment is empty"),
    session_review_not_found: ("Комментарий не найден", "Comment not found"),
    session_review_invalid_file: ("Файл ревью некорректен", "Review file is invalid"),
    session_review_saved: ("Ревью сохранено", "Review saved"),
    session_audit_rev: ("рев.", "rev"),
    session_review_resolved: ("решено", "resolved"),
    session_review_open: ("открыто", "open"),
    session_name_invalid: ("Недопустимое имя участника", "Invalid participant name"),

    // Rigging panel (skeleton, weights, preview, batch controls).
    rigging_title: ("Риггинг: скелет и веса", "Rigging: skeleton and weights"),
    rigging_add_joint: ("+ Сустав", "+ Joint"),
    rigging_add_chain: ("Цепочка", "Chain"),
    rigging_validate: ("Проверить", "Validate"),
    rigging_synthetic: ("Синтетика", "Synthetic"),
    rigging_native: ("Native", "Native"),
    rigging_skeleton: ("Скелет", "Skeleton"),
    rigging_joints: ("суставов", "joints"),
    rigging_selected_joint: ("Сустав", "Joint"),
    rigging_parent: ("родитель", "parent"),
    rigging_root: ("корень", "root"),
    rigging_rest: ("rest", "rest"),
    rigging_bind: ("bind", "bind"),
    rigging_limits: ("лимиты", "limits"),
    rigging_limits_on: ("вкл", "on"),
    rigging_limits_off: ("выкл", "off"),
    rigging_weights: ("Веса скиннинга", "Skin weights"),
    rigging_vertex: ("вершина", "vertex"),
    rigging_assign: ("Назначить", "Assign"),
    rigging_paint: ("Покрасить", "Paint"),
    rigging_normalize: ("Нормализовать", "Normalize"),
    rigging_clear_weights: ("Очистить", "Clear"),
    rigging_max_influences: ("макс. влияний", "max influences"),
    rigging_auto_weights: ("Авто-веса", "Auto weights"),
    rigging_brush: ("вес", "weight"),
    rigging_paint_strength: ("кисть", "brush"),
    rigging_preview: ("Превью скиннинга", "Skinning preview"),
    rigging_preview_build: ("Собрать превью", "Build preview"),
    rigging_preview_source: ("источник", "source"),
    rigging_preview_vertices: ("вершин", "vertices"),
    rigging_preview_triangles: ("треуг.", "tris"),
    rigging_preview_weighted: ("вершин с весами", "weighted vertices"),
    rigging_preview_displacement: ("смещение", "displacement"),
    rigging_preview_checksum: ("хеш", "hash"),
    rigging_preview_disabled: ("превью не собрано", "preview not built"),
    rigging_pose_joint: ("сустав позы", "pose joint"),
    rigging_weight_records: ("записей", "records"),
    ragdoll_title: ("Ragdoll-превью", "Ragdoll preview"),
    ragdoll_start: ("Старт", "Start"),
    ragdoll_reset: ("Сброс", "Reset"),
    ragdoll_play: ("Пуск", "Play"),
    ragdoll_pause: ("Пауза", "Pause"),
    ragdoll_step: ("Шаг", "Step"),
    ragdoll_impulse_xp: ("+X", "+X"),
    ragdoll_impulse_xn: ("-X", "-X"),
    ragdoll_impulse_yp: ("+Y", "+Y"),
    ragdoll_impulse_yn: ("-Y", "-Y"),
    ragdoll_save: ("Сохранить", "Save"),
    ragdoll_load: ("Загрузить", "Load"),
    ragdoll_status: ("Статус", "Status"),
    ragdoll_steps: ("шаги", "steps"),
    ragdoll_bodies: ("тела", "bodies"),
    ragdoll_joints: ("суставы", "joints"),
    ragdoll_joint: ("сустав", "joint"),
    ragdoll_active: ("активен", "active"),
    ragdoll_inactive: ("не активен", "inactive"),
    ragdoll_no_state: ("нет состояния", "no state"),
    rigging_undo: ("Отменить", "Undo"),
    rigging_redo: ("Повторить", "Redo"),
    rigging_batch_start: ("Начать группу", "Begin group"),
    rigging_batch_end: ("Завершить группу", "End group"),
    rigging_batch_cancel: ("Отменить группу", "Cancel group"),
    rigging_batch_active: ("группа открыта", "group open"),
    rigging_batch_idle: ("группа закрыта", "group closed"),
    rigging_batch_label: ("группа риггинга", "rigging group"),
    rigging_no_joint: ("сустав не выбран", "no joint selected"),
    rigging_vertex_prev: ("<", "<"),
    rigging_vertex_next: (">", ">"),
    rigging_limits_toggle: ("Лимиты", "Limits"),

    // Node graph and inspector.
    graph_add_prefix: ("+ Добавить", "+ Add"),
    graph_auto_layout: ("Авто-раскладка", "Auto Layout"),
    graph_reset: ("Сбросить граф", "Reset Graph"),
    inspector_position: ("позиция", "position"),
    inspector_node: ("Узел", "Node"),
    inspector_kind: ("тип", "kind"),
    inspector_links: ("связи", "links"),
    inspector_in: ("вход.", "in"),
    inspector_out: ("выход.", "out"),
    inspector_inputs: ("входы", "inputs"),
    inspector_outputs: ("выходы", "outputs"),
    inspector_parameters: ("Параметры:", "Parameters:"),
    inspector_last_result: ("Последний результат:", "Last result:"),
    inspector_not_run: ("ещё не запускалось", "not run yet"),
    inspector_reset_params: ("Сброс", "Reset Params"),
    inspector_delete: ("Удалить", "Delete"),
    inspector_add_node: ("Добавить узел", "Add Node"),
    inspector_link: ("Связь", "Link"),
    inspector_from: ("от", "from"),
    inspector_to: ("к", "to"),
    inspector_data_type: ("тип данных", "data type"),
    inspector_delete_link: ("Удалить связь", "Delete Link"),
    inspector_content: ("Ресурс", "Content"),
    inspector_source_builtin: (
        "источник: встроенный процедурный ассет",
        "source: built-in procedural asset"
    ),
    inspector_source_file: ("источник", "source"),
    inspector_content_apply: ("Применить", "Apply / Preview"),
    inspector_content_refresh: ("Обновить", "Refresh"),
    inspector_project_file: ("файл проекта", "project file"),
    inspector_selection: ("Выбранный объект", "Selected object"),
    inspector_scene_summary: ("Сводка сцены", "Scene summary"),
    inspector_project_summary: ("Проект", "Project"),
    inspector_transform: ("Трансформация", "Transform"),
    inspector_rotation: ("поворот", "rotation"),
    inspector_scale: ("масштаб", "scale"),
    inspector_anchors: ("якоря", "anchors"),
    inspector_layer: ("слой", "layer"),
    inspector_module: ("модуль", "module"),
    inspector_material: ("материал", "material"),
    inspector_collider: ("коллайдер", "collider"),
    inspector_visible: ("видимость", "visibility"),
    inspector_no_selection_hint: (
        "Выберите объект в «Сцене» или во вьюпорте",
        "Select an object in the Outliner or viewport"
    ),
    inspector_workspace: ("Рабочее пространство", "Workspace"),
    inspector_language: ("Язык", "Language"),
    inspector_theme: ("Тема", "Theme"),
    inspector_history: ("История", "History"),
    inspector_graph: ("Граф", "Graph"),
    inspector_scene_data: ("Сцена", "Scene"),
    inspector_nodes_count: ("узлов", "nodes"),
    inspector_links_count: ("связей", "links"),
    inspector_objects_count: ("объектов", "objects"),
    inspector_materials_count: ("материалов", "materials"),
    inspector_lights_count: ("светильников", "lights"),
    inspector_particles_count: ("частиц", "particles"),
    inspector_no_graph_selection: (
        "Узел или связь не выбраны",
        "No node or link selected"
    ),
    inspector_object_type: ("тип", "type"),
    inspector_summary: ("Сводка", "Summary"),
    inspector_selected_joint: ("Выбранный сустав", "Selected joint"),
    inspector_preview: ("Превью скиннинга", "Skinning preview"),
    inspector_preview_not_built: ("не собрано", "not built"),
    inspector_preview_built: ("собрано", "built"),
    inspector_weight_records: ("записей весов", "weight records"),
    inspector_sandbox_object: ("Объект превью", "Preview object"),
    inspector_sandbox_camera: ("Камера превью", "Preview camera"),
    inspector_sandbox_light: ("Свет сцены", "Scene light"),
    inspector_type_camera: ("камера", "camera"),
    inspector_type_light: ("свет", "light"),
    inspector_type_object: ("объект", "object"),
    inspector_asset_summary: ("Ресурс", "Asset"),
    inspector_asset_none: ("Ресурс не выбран", "No asset selected"),
    inspector_asset_type: ("тип", "type"),
    inspector_diagnostics: ("Диагностика", "Diagnostics"),
    inspector_diag_errors: ("ошибок", "errors"),
    inspector_diag_warnings: ("предупреждений", "warnings"),
    inspector_diag_profiler: ("профайлер", "profiler"),
    inspector_diag_no_frames: ("кадров ещё нет", "no frames yet"),
    inspector_selected_joint_data: ("Данные сустава", "Joint data"),
    inspector_joint_parent: ("родитель", "parent"),
    inspector_joint_rest: ("rest", "rest"),
    inspector_joint_limits: ("лимиты", "limits"),
    inspector_joint_weighted: ("вершин с весами", "weighted vertices"),

    // Outliner.
    outliner_search_hint: ("Поиск…", "Search…"),
    outliner_search_active: (
        "Ввод поиска (Esc — выход)",
        "Search input (Esc to exit)"
    ),
    outliner_layer_all: ("Все слои", "All layers"),
    outliner_filter_prefix: ("Слой", "Layer"),
    outliner_no_matches: ("Ничего не найдено", "No matches"),
    outliner_objects_count: ("объектов", "objects"),
    outliner_group_preview: ("Песочница", "Sandbox"),
    outliner_group_location: ("Локация", "Location"),
    outliner_group_skeleton: ("Скелет", "Skeleton"),
    outliner_group_graph: ("Узлы графа", "Graph nodes"),
    outliner_object: ("Объект", "Object"),
    outliner_camera: ("Камера", "Camera"),
    outliner_light: ("Свет", "Light"),
    outliner_joints_count: ("суставов", "joints"),
    outliner_nodes_count: ("узлов", "nodes"),
    outliner_visibility_tip: ("Показать/скрыть объект", "Show/hide object"),
    layer_ground: ("Земля", "Ground"),
    layer_structures: ("Строения", "Structures"),
    layer_props: ("Реквизит", "Props"),
    layer_nature: ("Природа", "Nature"),
    layer_interactive: ("Интерактив", "Interactive"),
    layer_triggers: ("Триггеры", "Triggers"),
    layer_decor: ("Декор", "Decor"),
    status_sel_object: ("выбр: объект", "sel: object"),
    status_sel_camera: ("выбр: камера", "sel: camera"),
    status_sel_light: ("выбр: свет", "sel: light"),
    status_sel_joint: ("выбр: сустав", "sel: joint"),

    // Console, content browser, profiler, status bar.
    console_title: ("Консоль", "Console"),
    console_entries: ("записей", "entries"),
    console_clear: ("Очистить", "Clear"),
    content_refresh: ("Обновить", "Refresh"),
    content_apply: ("Применить", "Apply"),
    content_items: ("элем.", "items"),
    content_scanned: ("просканировано", "scanned"),
    profiler_frame: ("кадр", "frame"),
    profiler_ms: ("мс", "ms"),
    profiler_frames: ("кадров", "frames"),
    profiler_total_avg: ("всего: среднее", "total avg"),
    profiler_min: ("мин", "min"),
    profiler_max: ("макс", "max"),
    profiler_input: ("ввод", "input"),
    profiler_update: ("обновление", "update"),
    profiler_render: ("рендер", "render"),
    profiler_present: ("показ", "present"),
    profiler_avg: ("(среднее)", "(avg)"),
    status_sel_node: ("выбр: узел", "sel: node"),
    status_sel_link: ("выбр: связь", "sel: link"),
    status_sel_content: ("выбр: ресурс", "sel: content"),
    status_sel_none: ("выбр: нет", "sel: none"),
    status_graph_zoom: ("масштаб графа", "graph zoom"),
    status_theme: ("тема", "theme"),
    status_last_error: ("последняя ошибка", "last error"),
    status_frames: ("кадров", "frames"),
    unit_bytes: ("Б", "B"),
    unit_kib: ("КиБ", "KiB"),
    unit_mib: ("МиБ", "MiB"),
    unit_gib: ("ГиБ", "GiB"),
    unit_rad: ("рад", "rad"),
    word_port: ("порт", "port"),
    yes: ("да", "yes"),
    no: ("нет", "no"),

    // Error/message prefixes composed with an engine error suffix.
    err_ui_theme_invalid: ("некорректная тема UI", "UI theme invalid"),
    err_scene_init: ("ошибка инициализации 3D-сцены", "3D scene init failed"),
    err_window_size: ("некорректный размер окна", "invalid window size"),
    err_dock_viewport: ("некорректная область док-панелей", "invalid dock viewport"),
    err_ui_input: ("ввод UI отклонён", "UI input rejected"),
    err_ui_begin: ("ошибка начала кадра UI", "UI frame begin failed"),
    err_ui_build: ("ошибка построения UI", "UI build error"),
    err_ui_end: ("ошибка завершения кадра UI", "UI frame end failed"),
    err_dock_interaction: ("взаимодействие с док-панелью отклонено", "dock interaction rejected"),
    err_dock_drag: ("перетаскивание панели отклонено", "dock drag rejected"),
    err_dock_drop: ("сброс панели отклонён", "dock drop rejected"),
    err_dock_draw: ("ошибка отрисовки док-панелей", "dock draw failed"),
    err_dock_layout: ("ошибка раскладки док-панелей", "dock layout failed"),
    err_dock_reset: ("ошибка сброса раскладки", "dock layout reset failed"),
    err_sample_link: ("не удалось создать связь примера", "sample link creation failed"),
    err_sample_node: ("не удалось создать узел примера", "failed to create sample node"),
    err_select_new_node: ("не удалось выделить новый узел", "select new node failed"),
    err_add_node: ("не удалось добавить узел", "add node failed"),
    err_delete_link: ("не удалось удалить связь", "delete link failed"),
    err_delete_node: ("не удалось удалить узел", "delete node failed"),
    err_link_drag: ("не удалось начать перетаскивание связи", "link drag failed"),
    err_select_node: ("не удалось выделить узел", "select node failed"),
    err_node_drag: ("не удалось начать перетаскивание узла", "node drag failed"),
    err_select_link: ("не удалось выделить связь", "select link failed"),
    err_node_drag_update: ("ошибка перетаскивания узла", "node drag update failed"),
    err_marquee_update: ("ошибка выделения рамкой", "marquee update failed"),
    err_link_drag_update: ("ошибка перетаскивания связи", "link drag update failed"),
    err_node_drag_end: ("не удалось завершить перетаскивание узла", "node drag end failed"),
    err_marquee_end: ("не удалось завершить выделение рамкой", "marquee end failed"),
    err_link_rejected: ("связь отклонена", "link rejected"),
    err_auto_run: ("автозапуск графа не удался", "graph auto-run failed"),
    err_auto_run_detail: ("автозапуск графа", "graph auto-run"),
    err_panel_focus: ("не удалось переключить фокус на панель", "focus panel failed"),
    err_panel_open: ("не удалось открыть панель", "open panel failed"),
    err_panel_close: ("не удалось закрыть панель", "close panel failed"),
    err_panel_cycle: ("ошибка переключения панели", "panel cycle failed"),
    err_dock_preset: ("не удалось применить пресет раскладки", "dock layout preset failed"),
    err_content_scan: ("ошибка сканирования ресурсов", "content scan failed"),
    err_project_path_empty: ("путь проекта пуст", "project path is empty"),
    err_scene_framebuffer_zero: ("размер кадра равен нулю", "framebuffer size is zero"),
    err_scene_camera_projection: ("ошибка проекции камеры", "camera projection failed"),
    err_scene_camera_view: ("ошибка матрицы вида камеры", "camera view failed"),
    err_scene_cmd_begin: ("ошибка начала буфера команд", "command buffer begin failed"),
    err_scene_cmd_push: ("команда отклонена", "command rejected"),
    err_scene_cmd_end: ("ошибка завершения буфера команд", "command buffer end failed"),
    err_scene_render: ("ошибка 3D-рендера", "3D render failed"),
    err_scene_mesh_upload: ("ошибка загрузки сетки", "mesh upload failed"),
    err_scene_texture_release: ("ошибка освобождения текстуры", "texture release failed"),
    err_scene_texture_upload: ("ошибка загрузки текстуры", "texture upload failed"),
    err_scene_material_release: ("ошибка освобождения материала", "material release failed"),
    err_scene_material_validate: ("ошибка проверки материала", "material validation failed"),
    err_scene_material_upload: ("ошибка загрузки материала", "material upload failed"),
    err_scene_renderer_release: ("ошибка освобождения рендерера", "renderer release failed"),
    err_scene_mesh_indices: ("число индексов сетки превышает u32", "mesh index count exceeds u32"),
    err_scene_mesh_arrays: ("массивы атрибутов сетки разной длины", "mesh attribute arrays have different lengths"),
    err_scene_mesh_validate: ("ошибка проверки сетки", "mesh validation failed"),
    err_scene_mesh_normals: ("ошибка проверки нормалей сетки", "mesh normal validation failed"),
    err_scene_fallback_texture: ("некорректная запасная текстура", "fallback texture invalid"),

    // Localization panel (T-327b).
    panel_localization: ("Локализация", "Localization"),
    toggle_localization: ("Лок", "Locz"),
    panel_replay: ("Replay / QA", "Replay / QA"),
    toggle_replay: ("Replay", "Replay"),
    panel_playtest: ("Плейтест", "Playtest"),
    toggle_playtest: ("Плей", "Play"),
    playtest_title: ("Плейтест (2D)", "Playtest (2D)"),
    playtest_play: ("Играть", "Play"),
    playtest_pause: ("Пауза", "Pause"),
    playtest_stop: ("Стоп", "Stop"),
    playtest_step: ("Шаг", "Step"),
    playtest_reset: ("Сброс", "Reset"),
    playtest_demo_scene: ("Демо-сцена", "Demo scene"),
    playtest_load_scene: ("Загрузить сцену", "Load scene"),
    playtest_save_scene: ("Сохранить сцену", "Save scene"),
    playtest_load_state: ("Загрузить state", "Load state"),
    playtest_save_state: ("Сохранить state", "Save state"),
    playtest_scene: ("Сцена", "Scene"),
    playtest_session: ("Сессия", "Session"),
    playtest_status: ("Статус", "Status"),
    playtest_objects: ("Объекты", "Objects"),
    playtest_selected: ("Выбран", "Selected"),
    playtest_time: ("Время", "Time"),
    playtest_steps: ("Шаги", "Steps"),
    playtest_seed: ("Сид", "Seed"),
    playtest_dt: ("dt", "dt"),
    playtest_velocity: ("Скорость", "Velocity"),
    playtest_position: ("Позиция", "Position"),
    playtest_playing: ("ИГРА", "PLAYING"),
    playtest_paused: ("ПАУЗА", "PAUSED"),
    playtest_stopped: ("ОСТАНОВЛЕНО", "STOPPED"),
    playtest_hint: ("WASD/стрелки — движение (в Play)", "WASD/Arrows — move (in Play)"),
    replay_title: ("Replay / QA ?????????", "Replay / QA Inspector"),
    replay_load: ("?????????", "Load"),
    replay_reload: ("??????????", "Reload"),
    replay_verify: ("?????????", "Verify"),
    replay_play: ("????", "Play"),
    replay_pause: ("?????", "Pause"),
    replay_step: ("???", "Step"),
    replay_reset: ("?????", "Reset"),
    replay_export: ("?????", "Export report"),
    replay_diff_mode: ("Diff", "Diff"),
    replay_no_recording: ("?????? replay ?? ?????????", "No replay recording loaded"),
    replay_no_selection: ("???? ?? ??????", "No frame selected"),
    replay_frames: ("?????", "Frames"),
    replay_details: ("?????? ?????", "Frame details"),
    replay_diff: ("?????????", "Diff"),
    replay_primary: ("???????? ??????", "Primary recording"),
    replay_secondary: ("?????? ??????", "Secondary recording"),
    replay_none: ("???", "none"),
    loc_search_hint: ("Поиск по ключу/ru/en…", "Search key/ru/en…"),
    loc_filter: ("Фильтр", "Filter"),
    loc_selected: ("Выбрано", "Selected"),
    loc_width_limit: ("Лимит ширины", "Width limit"),
    loc_export: ("Экспорт каталога", "Export catalog"),
    loc_pseudo: ("Псевдо", "Pseudo"),
    loc_total: ("Всего", "Total"),
    loc_overflow: ("Переполнение", "Overflow"),
    loc_empty: ("Пустые", "Empty"),
    loc_same: ("RU=EN", "RU=EN"),
    loc_longest: ("Самая длинная", "Longest"),
    loc_key: ("Ключ", "Key"),
    loc_units: ("ед.", "units"),
    loc_no_selection: ("Строка не выбрана", "No string selected"),
    loc_preview: ("Предпросмотр", "Preview"),
    loc_catalog_path: ("Каталог", "Catalog"),
}

macro_rules! msg_fn {
    ($(#[$meta:meta])* $name:ident ( lang $(, $arg:ident : $ty:ty)* $(,)? ) => { ru: $ru:expr, en: $en:expr $(,)? }) => {
        $(#[$meta])*
        #[must_use]
        pub fn $name(lang: Lang $(, $arg: $ty)*) -> String {
            match lang {
                Lang::Ru => format!($ru $(, $arg)*),
                Lang::En => format!($en $(, $arg)*),
            }
        }
    };
}

msg_fn!(msg_unknown_lang(lang, text: &str) => {
    ru: "неизвестный язык интерфейса '{}' (ожидается 'ru' или 'en')",
    en: "unknown UI language '{}' (expected 'ru' or 'en')"
});
msg_fn!(msg_unknown_theme(lang, text: &str) => {
    ru: "неизвестная тема '{}'",
    en: "unknown theme '{}'"
});
msg_fn!(msg_unknown_node_kind(lang, text: &str) => {
    ru: "неизвестный тип узла '{}'",
    en: "unknown node kind '{}'"
});
msg_fn!(msg_unknown_mesh_shape(lang, text: &str) => {
    ru: "неизвестная форма сетки '{}'",
    en: "unknown mesh shape '{}'"
});
msg_fn!(msg_unknown_texture_preview(lang, text: &str) => {
    ru: "неизвестный предпросмотр текстуры '{}'",
    en: "unknown texture preview '{}'"
});

// Font / text painter messages.
msg_fn!(font_loaded(lang, path: &str) => {
    ru: "шрифт загружен: {}",
    en: "font loaded: {}"
});
msg_fn!(font_fallback(lang, label: &str, attempts: &str) => {
    ru: "системный TTF-шрифт недоступен; используется {} (проверены: {})",
    en: "no system TTF font available; using {} (tried {})"
});
msg_fn!(font_missing_cyrillic(lang) => {
    ru: "шрифт не содержит кириллических глифов",
    en: "font has no Cyrillic glyphs"
});
msg_fn!(font_attempt(lang, path: &str, error: &str) => {
    ru: "{}: {}",
    en: "{}: {}"
});
msg_fn!(err_text_size(lang, value: f32) => {
    ru: "некорректный размер текста {}",
    en: "invalid text size {}"
});
msg_fn!(err_text_ppp(lang, value: f32) => {
    ru: "некорректный масштаб пикселей {}",
    en: "invalid pixels-per-point {}"
});
msg_fn!(err_text_fallback_no_entries(lang) => {
    ru: "пиксельный fallback не имеет подготовленных записей",
    en: "pixel-font fallback has no shaped entries"
});
msg_fn!(err_text_shaping(lang, error: &str) => {
    ru: "ошибка шейпинга текста: {}",
    en: "text shaping failed: {}"
});
msg_fn!(err_text_atlas(lang, error: &str) => {
    ru: "некорректный атлас текста: {}",
    en: "text atlas is invalid: {}"
});
msg_fn!(err_text_atlas_exhausted(lang) => {
    ru: "пространство идентификаторов атласов текста исчерпано",
    en: "text atlas id space exhausted"
});
msg_fn!(err_text_entry_missing(lang) => {
    ru: "запись кэша текста исчезла",
    en: "text cache entry disappeared"
});
msg_fn!(err_text_origin(lang) => {
    ru: "начало текста должно быть конечным числом",
    en: "text origin must be finite"
});
msg_fn!(err_text_draw(lang, error: &str) => {
    ru: "ошибка отрисовки текста: {}",
    en: "text draw failed: {}"
});
msg_fn!(err_pixel_geometry(lang) => {
    ru: "некорректная геометрия пиксельного текста",
    en: "invalid pixel-font text geometry"
});
msg_fn!(err_pixel_ppp(lang) => {
    ru: "некорректный масштаб пикселей",
    en: "invalid pixels-per-point"
});
msg_fn!(err_pixel_rect(lang, error: &str) => {
    ru: "ошибка прямоугольника пиксельного глифа: {}",
    en: "pixel glyph rect failed: {}"
});
msg_fn!(err_pixel_draw(lang, error: &str) => {
    ru: "ошибка отрисовки пиксельного глифа: {}",
    en: "pixel glyph draw failed: {}"
});

// Theme / model lifecycle / logging messages.
msg_fn!(theme_log(lang, theme: &str) => {
    ru: "тема: {}",
    en: "theme: {}"
});
msg_fn!(editor_ready(lang, width: u32, height: u32, panels: usize, font: &str) => {
    ru: "Редактор 3Tone готов: {}x{} · панелей: {} · шрифт: {}",
    en: "3Tone Editor ready: {}x{} · dock panels: {} · font: {}"
});
msg_fn!(msg_content_scanned_at_start(lang, count: usize, path: &str) => {
    ru: "браузер ресурсов просканировал файлов: {} в {}",
    en: "content browser scanned {} file(s) in {}"
});
msg_fn!(msg_project_path(lang, path: &str) => {
    ru: "путь проекта: {}",
    en: "project path: {}"
});
msg_fn!(msg_project_dir_empty(lang) => {
    ru: "путь директории проекта пуст",
    en: "project directory path is empty"
});
msg_fn!(msg_project_dir_invalid(lang, path: &str) => {
    ru: "некорректная директория проекта '{}': это файл, а не папка",
    en: "invalid project directory '{}': it is a file, not a folder"
});
msg_fn!(msg_project_dir_missing(lang, path: &str) => {
    ru: "директория проекта не найдена: '{}'",
    en: "project directory not found: '{}'"
});
msg_fn!(msg_project_dir_not_empty(lang, path: &str) => {
    ru: "директория '{}' не пуста; выберите пустую папку или создайте вложенный проект",
    en: "directory '{}' is not empty; choose an empty folder or create a nested project"
});
msg_fn!(msg_project_manifest_missing(lang, path: &str) => {
    ru: "в директории '{}' нет манифеста проекта project.ogon",
    en: "directory '{}' has no project.ogon manifest"
});
msg_fn!(msg_project_path_invalid(lang, path: &str) => {
    ru: "путь проекта '{}' не является директорией или файлом project.ogon",
    en: "project path '{}' is neither a directory nor a project.ogon file"
});
msg_fn!(msg_project_create_dir(lang, path: &str, error: &str) => {
    ru: "не удалось создать папку проекта '{}': {}",
    en: "failed to create project folder '{}': {}"
});
msg_fn!(msg_project_browser_read(lang, path: &str, error: &str) => {
    ru: "не удалось прочитать содержимое папки '{}': {}",
    en: "failed to read directory '{}': {}"
});
msg_fn!(msg_project_name_exhausted(lang, path: &str) => {
    ru: "не удалось подобрать свободное имя проекта NewProject в '{}'",
    en: "could not find a free NewProject name in '{}'"
});
msg_fn!(msg_project_created(lang, path: &str) => {
    ru: "проект создан: {}",
    en: "project created: {}"
});
msg_fn!(msg_project_saved_as(lang, path: &str) => {
    ru: "проект сохранён как: {}",
    en: "project saved as: {}"
});
msg_fn!(msg_project_quick_unavailable(lang, name: &str) => {
    ru: "быстрая папка '{}' недоступна",
    en: "quick folder '{}' is unavailable"
});
msg_fn!(msg_project_recent_index(lang, index: usize) => {
    ru: "недавний проект #{} не найден",
    en: "recent project #{} not found"
});
msg_fn!(msg_project_json_not_internal(lang, path: &str) => {
    ru: "JSON не является внутренним форматом проекта: '{}'. Редактор читает и сохраняет только OGON (.ogon / #!ogon); сконвертируйте JSON в OGON через CLI (convert-graph) вне редактора",
    en: "JSON is not an internal project format: '{}'. The editor reads and writes only OGON (.ogon / #!ogon); convert JSON to OGON externally via the CLI (convert-graph) outside the editor"
});
msg_fn!(msg_project_json_save_rejected(lang, path: &str) => {
    ru: "нельзя сохранить проект в JSON-файл '{}': JSON — внешний формат, а не внутренний. Сохраняйте проект в OGON (.ogon); сконвертировать в JSON можно только вне редактора через CLI (convert-graph)",
    en: "cannot save the project as JSON file '{}': JSON is an external format, not an internal one. Save the project as OGON (.ogon); JSON conversion is only available externally via the CLI (convert-graph)"
});
msg_fn!(msg_scene_json_not_internal(lang, path: &str) => {
    ru: "JSON не является внутренним форматом сцены: '{}'. Редактор читает и сохраняет сцены только в OGON (.ogon / #!ogon); сконвертируйте JSON в OGON через CLI (convert-scene) вне редактора",
    en: "JSON is not an internal scene format: '{}'. The editor reads and writes scenes only as OGON (.ogon / #!ogon); convert JSON to OGON externally via the CLI (convert-scene) outside the editor"
});
msg_fn!(msg_scene_json_save_rejected(lang, path: &str) => {
    ru: "нельзя сохранить сцену в JSON-файл '{}': JSON — внешний формат, а не внутренний. Сохраняйте сцену в OGON (.ogon); сконвертировать в JSON можно только вне редактора через CLI (convert-scene)",
    en: "cannot save the scene as JSON file '{}': JSON is an external format, not an internal one. Save the scene as OGON (.ogon); JSON conversion is only available externally via the CLI (convert-scene)"
});
msg_fn!(msg_recent_save_failed(lang, path: &str, error: &str) => {
    ru: "не удалось сохранить список недавних проектов '{}': {}",
    en: "failed to save recent projects '{}': {}"
});
msg_fn!(msg_project_location_missing(lang) => {
    ru: "сцена локации отсутствует",
    en: "location scene is missing"
});
msg_fn!(msg_location_bundle_restore_failed(lang, path: &str, error: &str) => {
    ru: "не удалось откатить '{}' после ошибки записи проекта: {}",
    en: "failed to roll back '{}' after project write error: {}"
});
msg_fn!(msg_new_project(lang) => {
    ru: "Новый проект: восстановлены пример графа и раскладка по умолчанию",
    en: "New project: sample graph and default dock layout restored"
});
msg_fn!(msg_sample_graph_reset(lang) => {
    ru: "пример графа сброшен",
    en: "sample graph reset"
});

msg_fn!(msg_dcc_created(lang, name: &str, verts: usize, faces: usize) => {
    ru: "DCC: создан примитив {} ({} вершин, {} граней)",
    en: "DCC: created primitive {} ({} vertices, {} faces)"
});
msg_fn!(msg_dcc_saved(lang, path: &str) => {
    ru: "DCC: документ сохранён: {}",
    en: "DCC: document saved: {}"
});
msg_fn!(msg_dcc_loaded(lang, path: &str) => {
    ru: "DCC: документ загружен: {}",
    en: "DCC: document loaded: {}"
});
msg_fn!(msg_dcc_load_failed(lang, path: &str, error: &str) => {
    ru: "DCC: ошибка загрузки '{}': {}",
    en: "DCC: load failed '{}': {}"
});
msg_fn!(msg_dcc_save_failed(lang, path: &str, error: &str) => {
    ru: "DCC: ошибка сохранения '{}': {}",
    en: "DCC: save failed '{}': {}"
});
msg_fn!(msg_dcc_op_failed(lang, op: &str, error: &str) => {
    ru: "DCC: ошибка операции {}: {}",
    en: "DCC: {} failed: {}"
});
msg_fn!(msg_dcc_valid(lang) => {
    ru: "DCC: документ валиден",
    en: "DCC: document is valid"
});
msg_fn!(msg_dcc_invalid(lang, error: &str) => {
    ru: "DCC: документ невалиден: {}",
    en: "DCC: document invalid: {}"
});
msg_fn!(msg_dcc_undo(lang) => {
    ru: "DCC: отмена выполнена",
    en: "DCC: undo applied"
});
msg_fn!(msg_dcc_redo(lang) => {
    ru: "DCC: повтор выполнен",
    en: "DCC: redo applied"
});
msg_fn!(msg_dcc_nothing_to_undo(lang) => {
    ru: "DCC: нечего отменять",
    en: "DCC: nothing to undo"
});
msg_fn!(msg_dcc_nothing_to_redo(lang) => {
    ru: "DCC: нечего повторять",
    en: "DCC: nothing to redo"
});
msg_fn!(msg_dcc_no_selection(lang, what: &str) => {
    ru: "DCC: нет подходящего выделения для {}",
    en: "DCC: no suitable selection for {}"
});

msg_fn!(msg_dcc_uv_projected(lang, projection: &str, verts: usize, degenerate: usize) => {
    ru: "DCC: UV нанесены ({}), вершин={}, вырожденных={}",
    en: "DCC: UV projected ({}), vertices={}, degenerate={}"
});

msg_fn!(msg_dcc_uv_project_failed(lang, error: &str) => {
    ru: "DCC: ошибка UV-проекции: {}",
    en: "DCC: UV projection failed: {}"
});

msg_fn!(msg_dcc_uv_valid(lang, verts: usize, faces: usize) => {
    ru: "DCC: UV корректны (вершин={}, граней={})",
    en: "DCC: UV valid (vertices={}, faces={})"
});

msg_fn!(msg_dcc_uv_invalid(lang, error: &str) => {
    ru: "DCC: ошибка UV: {}",
    en: "DCC: UV invalid: {}"
});

msg_fn!(msg_dcc_uv_pack_ok(lang, rects: usize, used_w: f32, used_h: f32) => {
    ru: "DCC: UV упакованы (rects={}, used={:.3}x{:.3})",
    en: "DCC: UV packed (rects={}, used={:.3}x{:.3})"
});

msg_fn!(msg_dcc_uv_pack_failed(lang, error: &str) => {
    ru: "DCC: ошибка упаковки UV: {}",
    en: "DCC: UV pack failed: {}"
});

msg_fn!(msg_dcc_bake_ok(lang, path: &str, filled: usize, covered: usize, skipped: usize, clamped: usize, padded: usize) => {
    ru: "DCC: запечено {} (filled={}, triangles={}, skipped={}, clamped={}, padded={})",
    en: "DCC: baked {} (filled={}, triangles={}, skipped={}, clamped={}, padded={})"
});

msg_fn!(msg_dcc_bake_failed(lang, error: &str) => {
    ru: "DCC: ошибка запекания: {}",
    en: "DCC: bake failed: {}"
});

msg_fn!(msg_dcc_rig_not_bound(lang) => {
    ru: "Риг: не привязан (выберите скелет и нажмите Привязать)",
    en: "Rig: not bound (select skeleton and press Bind)",
});
msg_fn!(msg_dcc_rig_bound(lang, vertices: usize, joints: usize, max_inf: usize, min_sum: f32, max_sum: f32, mode: &str) => {
    ru: "Риг: вершины={} суставы={} макс.влияний={} сумма=[{:.3}..{:.3}] режим={}",
    en: "Rig: vertices={} joints={} max influences={} sum=[{:.3}..{:.3}] mode={}",
});
msg_fn!(msg_dcc_rig_pose_reset(lang) => {
    ru: "Риг: поза сброшена в bind",
    en: "Rig: pose reset to bind",
});
msg_fn!(msg_dcc_rig_pose_updated(lang, joint: usize, angle: f32) => {
    ru: "Риг: сустав {} угол {:.1}°",
    en: "Rig: joint {} angle {:.1}°",
});
msg_fn!(msg_dcc_rig_pose_error(lang, error: &str) => {
    ru: "Риг: ошибка позы/деформации: {}",
    en: "Rig: pose/deform error: {}",
});
msg_fn!(msg_dcc_rig_invalid_angle(lang) => {
    ru: "Риг: некорректный угол",
    en: "Rig: invalid angle",
});
msg_fn!(msg_dcc_rig_saved(lang, path: &str) => {
    ru: "DCC риг сохранён: {}",
    en: "DCC rig saved: {}",
});
msg_fn!(msg_dcc_rig_save_failed(lang, path: &str, error: &str) => {
    ru: "Ошибка сохранения DCC рига {}: {}",
    en: "Failed to save DCC rig {}: {}",
});
msg_fn!(msg_dcc_rig_loaded(lang, path: &str) => {
    ru: "DCC риг загружен: {}",
    en: "DCC rig loaded: {}",
});
msg_fn!(msg_dcc_rig_load_failed(lang, path: &str, error: &str) => {
    ru: "Ошибка загрузки DCC рига {}: {}",
    en: "Failed to load DCC rig {}: {}",
});
msg_fn!(msg_dcc_rig_load_no_file(lang, path: &str) => {
    ru: "Файл рига не найден: {}",
    en: "Rig file not found: {}",
});
msg_fn!(msg_dcc_rig_no_rig_to_save(lang) => {
    ru: "Риг не привязан — нечего сохранять",
    en: "No rig bound — nothing to save",
});
msg_fn!(msg_dcc_rig_no_skeleton_for_load(lang) => {
    ru: "Риг: нет скелета/позы для проверки загруженного рига",
    en: "Rig: no skeleton/pose to validate loaded rig",
});
msg_fn!(msg_dcc_rig_ik_solved(lang, iters: u32, error: f32, converged: bool) => {
    ru: "IK: сходится={} итерации={} ошибка={:.4}",
    en: "IK: converged={} iterations={} error={:.4}",
});
msg_fn!(msg_dcc_rig_ik_error(lang, error: &str) => {
    ru: "IK: ошибка: {}",
    en: "IK error: {}",
});
msg_fn!(msg_dcc_rig_ik_no_chain(lang) => {
    ru: "IK: нет цепочки (нужен скелет с >=2 суставами)",
    en: "IK: no chain (need skeleton with >=2 joints)",
});
msg_fn!(msg_anim_limit_tracks(lang, max: usize) => {
    ru: "Слишком много дорожек (макс. {})",
    en: "Too many tracks (max {})",
});
msg_fn!(msg_anim_limit_keys(lang, max: usize) => {
    ru: "Слишком много ключей (макс. {})",
    en: "Too many keys (max {})",
});
msg_fn!(msg_anim_limit_events(lang, max: usize) => {
    ru: "Слишком много событий (макс. {})",
    en: "Too many events (max {})",
});
msg_fn!(msg_anim_saved(lang, path: &str) => {
    ru: "Анимация сохранена: {}",
    en: "Animation saved: {}",
});
msg_fn!(msg_anim_loaded(lang, path: &str) => {
    ru: "Анимация загружена: {}",
    en: "Animation loaded: {}",
});
msg_fn!(msg_anim_save_failed(lang, path: &str, error: &str) => {
    ru: "Не удалось сохранить анимацию '{}': {}",
    en: "Failed to save animation '{}': {}",
});
msg_fn!(msg_anim_load_failed(lang, path: &str, error: &str) => {
    ru: "Не удалось загрузить анимацию '{}': {}",
    en: "Failed to load animation '{}': {}",
});

msg_fn!(msg_added_node(lang, id: u64, title: &str) => {
    ru: "добавлен узел #{} '{}'",
    en: "added node #{} '{}'"
});
msg_fn!(#[cfg(test)] msg_connected_ports(lang, from_node: u64, from_port: u32, to_node: u64, to_port: u32) => {
    ru: "соединены узел #{} порт {} -> узел #{} порт {}",
    en: "connected node #{} port {} -> node #{} port {}"
});
msg_fn!(msg_deleted_link(lang, id: u64) => {
    ru: "удалена связь #{}",
    en: "deleted link #{}"
});
msg_fn!(msg_deleted_node(lang, id: u64, title: &str) => {
    ru: "удалён узел #{} '{}'",
    en: "deleted node #{} '{}'"
});
msg_fn!(msg_reset_node_metadata_missing(lang) => {
    ru: "сброс параметров: у узла нет метаданных",
    en: "reset parameters: node has no metadata"
});
msg_fn!(msg_reset_node_params(lang, id: u64) => {
    ru: "параметры узла #{} сброшены",
    en: "reset parameters on node #{}"
});
msg_fn!(msg_node_no_metadata(lang, id: u64) => {
    ru: "узел #{} не имеет метаданных",
    en: "node #{} has no metadata"
});
msg_fn!(msg_node_no_parameter(lang, id: u64, name: &str) => {
    ru: "у узла #{} нет параметра '{}'",
    en: "node #{} has no parameter '{}'"
});
msg_fn!(msg_auto_layout_applied(lang) => {
    ru: "авто-раскладка применена",
    en: "auto-layout applied"
});
msg_fn!(msg_auto_layout_skipped(lang, failed: usize) => {
    ru: "авто-раскладка пропустила некорректных позиций узлов: {}",
    en: "auto-layout skipped {} invalid node position(s)"
});
msg_fn!(msg_dragging_link(lang, id: u64) => {
    ru: "перетаскивание связи от узла #{}",
    en: "dragging link from node #{}"
});
msg_fn!(msg_selected_node(lang, id: u64, title: &str) => {
    ru: "выбран узел #{} '{}'",
    en: "selected node #{} '{}'"
});
msg_fn!(msg_selected_link(lang, id: u64) => {
    ru: "выбрана связь #{}",
    en: "selected link #{}"
});
msg_fn!(msg_moved_node(lang, id: u64, x: f32, y: f32) => {
    ru: "узел #{} перемещён в ({:.1}, {:.1})",
    en: "moved node #{} to ({:.1}, {:.1})"
});
msg_fn!(msg_marquee_selected(lang, count: usize) => {
    ru: "рамкой выделено узлов: {}",
    en: "marquee selected {} node(s)"
});
msg_fn!(msg_created_link(lang, id: u64) => {
    ru: "создана связь #{}",
    en: "created link #{}"
});
msg_fn!(msg_graph_out_of_sync(lang) => {
    ru: "документ графа и метаданные узлов рассинхронизированы",
    en: "graph document and node metadata are out of sync"
});
msg_fn!(msg_add_core_node(lang, id: u64, error: &str) => {
    ru: "добавить узел #{}: {}",
    en: "add node #{}: {}"
});
msg_fn!(msg_link_missing_source(lang, id: u64) => {
    ru: "связь #{} ссылается на отсутствующий исходный узел",
    en: "link #{} references a missing source node"
});
msg_fn!(msg_link_missing_target(lang, id: u64) => {
    ru: "связь #{} ссылается на отсутствующий целевой узел",
    en: "link #{} references a missing target node"
});
msg_fn!(msg_link_context(lang, id: u64, error: &str) => {
    ru: "связь #{}: {}",
    en: "link #{}: {}"
});
msg_fn!(msg_execution_failed(lang, error: &str) => {
    ru: "ошибка выполнения: {}",
    en: "execution failed: {}"
});
msg_fn!(msg_no_scene_output(lang, count: usize) => {
    ru: "выполнено узлов: {}; узел SceneOutput отсутствует",
    en: "{} node(s) executed; no SceneOutput node"
});
msg_fn!(msg_nodes_executed(lang, count: usize) => {
    ru: "выполнено узлов: {}",
    en: "{} node(s) executed"
});
msg_fn!(msg_scene_output_metadata_missing(lang) => {
    ru: "отсутствуют метаданные SceneOutput",
    en: "SceneOutput metadata is missing"
});
msg_fn!(msg_scene_input_not_connected(lang, input: &str) => {
    ru: "вход SceneOutput '{}' не подключён",
    en: "SceneOutput {} input is not connected"
});
msg_fn!(msg_validated(lang, label: &str, detail: &str) => {
    ru: "{} — успешно: {}",
    en: "{} OK: {}"
});
msg_fn!(msg_validate_status_ok(lang, label: &str) => {
    ru: "{}: успешно",
    en: "{} OK"
});
msg_fn!(msg_validate_failed(lang, label: &str, error: &str) => {
    ru: "{}: ошибка — {}",
    en: "{} failed: {}"
});
msg_fn!(msg_validate_status_failed(lang, label: &str) => {
    ru: "{}: ошибка",
    en: "{} failed"
});
msg_fn!(msg_run_stopped(lang) => {
    ru: "Запуск остановлен",
    en: "Run stopped"
});
msg_fn!(msg_run_started(lang) => {
    ru: "Запуск выполнен",
    en: "Run started"
});
msg_fn!(msg_animation_paused(lang) => {
    ru: "Анимация приостановлена",
    en: "Animation paused"
});
msg_fn!(msg_animation_resumed(lang) => {
    ru: "Анимация продолжена",
    en: "Animation resumed"
});
msg_fn!(msg_pause_ignored(lang) => {
    ru: "Пауза проигнорирована: воспроизведение графа остановлено",
    en: "Pause ignored: graph playback is stopped"
});
msg_fn!(msg_step_phase(lang, phase: f32) => {
    ru: "Шаг: фаза {:.3} рад",
    en: "Step: phase {:.3} rad"
});
msg_fn!(msg_theme_switched(lang, theme: &str) => {
    ru: "тема переключена на {}",
    en: "theme switched to {}"
});
msg_fn!(msg_quit_requested(lang) => {
    ru: "Запрошен выход",
    en: "Quit requested"
});
msg_fn!(msg_language_notice(lang) => {
    ru: "Язык интерфейса: русский",
    en: "UI language: English"
});
msg_fn!(msg_opened_panel(lang, title: &str) => {
    ru: "открыта панель '{}'",
    en: "opened panel '{}'"
});
msg_fn!(msg_closed_panel(lang, title: &str) => {
    ru: "закрыта панель '{}'",
    en: "closed panel '{}'"
});
msg_fn!(msg_panel_error(lang, prefix: &str, title: &str, error: &str) => {
    ru: "{} '{}': {}",
    en: "{} '{}': {}"
});
msg_fn!(msg_viewport_camera_reset(lang) => {
    ru: "камера вьюпорта сброшена",
    en: "viewport camera reset"
});
msg_fn!(msg_content_refresh(lang, count: usize) => {
    ru: "обновление ресурсов: просканировано файлов: {}",
    en: "content refresh: {} file(s) scanned"
});
msg_fn!(msg_content_selected(lang, name: &str, kind: &str, detail: &str) => {
    ru: "выбран ресурс: {} [{}] {}",
    en: "content selected: {} [{}] {}"
});
msg_fn!(msg_content_no_selection(lang) => {
    ru: "применение ресурса: ничего не выбрано",
    en: "content apply: no selection"
});
msg_fn!(msg_content_apply(lang, message: &str) => {
    ru: "применение ресурса: {}",
    en: "content apply: {}"
});
msg_fn!(msg_product_saved_status(lang, path: &str) => {
    ru: "сохранено {}",
    en: "saved {}"
});
msg_fn!(msg_project_saved(lang, path: &str) => {
    ru: "проект сохранён: {}",
    en: "project saved: {}"
});
msg_fn!(msg_project_loaded_status(lang, path: &str) => {
    ru: "загружено {}",
    en: "loaded {}"
});
msg_fn!(msg_project_loaded(lang, path: &str) => {
    ru: "проект загружен: {}",
    en: "project loaded: {}"
});
msg_fn!(msg_save_failed(lang, error: &str) => {
    ru: "ошибка сохранения: {}",
    en: "save failed: {}"
});
msg_fn!(msg_load_failed(lang, error: &str) => {
    ru: "ошибка загрузки: {}",
    en: "load failed: {}"
});
msg_fn!(msg_unsupported_schema(lang, schema: u64) => {
    ru: "неподдерживаемая версия схемы проекта {}",
    en: "unsupported project schema {}"
});
msg_fn!(msg_create_project_folder(lang, path: &str, error: &str) => {
    ru: "создание папки проекта '{}': {}",
    en: "create project folder '{}': {}"
});
msg_fn!(msg_write_file(lang, path: &str, error: &str) => {
    ru: "запись '{}': {}",
    en: "write '{}': {}"
});
msg_fn!(msg_read_file(lang, path: &str, error: &str) => {
    ru: "чтение '{}': {}",
    en: "read '{}': {}"
});
msg_fn!(msg_parse_file(lang, path: &str, error: &str) => {
    ru: "разбор '{}': {}",
    en: "parse '{}': {}"
});
msg_fn!(msg_ogon_parse(lang, error: &str) => {
    ru: "разбор OGON: {}",
    en: "OGON parse failed: {}"
});
msg_fn!(msg_ogon_serialize_project(lang, error: &str) => {
    ru: "сериализация OGON-проекта: {}",
    en: "project OGON serialization failed: {}"
});
msg_fn!(msg_ogon_expected_object(lang, context: &str) => {
    ru: "{}: ожидался объект OGON",
    en: "{}: expected an OGON object"
});
msg_fn!(msg_ogon_expected_type(lang, context: &str, expected: &str, actual: &str) => {
    ru: "{}: ожидался тип {}, получено {}",
    en: "{}: expected {} type, got {}"
});
msg_fn!(msg_project_ogon_version(lang, expected: &str, found: &str) => {
    ru: "неподдерживаемая версия OGON-проекта '{}' (ожидалась '{}')",
    en: "unsupported project OGON version '{}' (expected '{}')"
});
msg_fn!(msg_project_ogon_format(lang, expected: &str, found: &str) => {
    ru: "неподдерживаемый формат OGON-проекта '{}' (ожидался '{}')",
    en: "unsupported project OGON format '{}' (expected '{}')"
});
msg_fn!(msg_project_ogon_schema(lang, expected: &str, found: &str) => {
    ru: "неподдерживаемая схема OGON-проекта '{}' (ожидалась '{}')",
    en: "unsupported project OGON schema '{}' (expected '{}')"
});
msg_fn!(msg_project_ogon_missing_metadata(lang, key: &str) => {
    ru: "OGON-проект: отсутствуют метаданные '{}'",
    en: "project OGON: missing metadata '{}'"
});
msg_fn!(msg_project_ogon_unknown_metadata(lang, key: &str) => {
    ru: "OGON-проект: неизвестные метаданные '{}'",
    en: "project OGON: unknown metadata '{}'"
});
msg_fn!(msg_project_ogon_duplicate_node(lang, id: &str) => {
    ru: "OGON-проект: дублирующийся узел '{}'",
    en: "project OGON: duplicate node '{}'"
});
msg_fn!(msg_project_ogon_duplicate_attribute(lang, key: &str) => {
    ru: "OGON-проект: дублирующийся атрибут '{}'",
    en: "project OGON: duplicate attribute '{}'"
});
msg_fn!(msg_project_ogon_duplicate_metadata(lang, key: &str) => {
    ru: "OGON-проект: дублирующиеся метаданные '{}'",
    en: "project OGON: duplicate metadata '{}'"
});
msg_fn!(msg_project_ogon_unknown_node(lang, type_name: &str, id: &str) => {
    ru: "неизвестный узел OGON-проекта @{} '{}'",
    en: "unknown project OGON node @{} '{}'"
});
msg_fn!(msg_project_ogon_missing_project(lang) => {
    ru: "OGON-проект не содержит узел @Project project",
    en: "project OGON document is missing the @Project project node"
});
msg_fn!(msg_project_ogon_unexpected_blocks(lang) => {
    ru: "OGON-проект не должен содержать @data/@table/@template/@schema",
    en: "project OGON document must not contain @data/@table/@template/@schema"
});
msg_fn!(msg_project_ogon_unexpected_tags(lang, context: &str) => {
    ru: "{}: теги не поддерживаются",
    en: "{}: tags are not supported"
});
msg_fn!(msg_project_ogon_node_id(lang, id: &str) => {
    ru: "некорректный идентификатор узла графа '{}'",
    en: "invalid graph node id '{}'"
});
msg_fn!(msg_project_ogon_edge_type(lang, found: &str) => {
    ru: "неподдерживаемый тип связи графа '{}' (ожидался 'connection')",
    en: "unsupported graph link type '{}' (expected 'connection')"
});
msg_fn!(msg_project_ogon_edge_shape(lang) => {
    ru: "связь графа должна быть однонаправленным гиперребром (выход -> вход)",
    en: "a graph link must be a directed hyperedge (output -> input)"
});
msg_fn!(msg_project_ogon_edge_extra(lang) => {
    ru: "связь графа не должна содержать атрибуты и теги",
    en: "a graph link must not contain attributes or tags"
});
msg_fn!(msg_project_ogon_edge_endpoints(lang, got: usize) => {
    ru: "связь графа должна иметь 2 конечные точки, получено {}",
    en: "a graph link must have 2 endpoints, got {}"
});
msg_fn!(msg_project_ogon_link_port(lang, which: &str, port: u32, node: u64) => {
    ru: "связь графа: порт {} {} не существует у узла {}",
    en: "graph link: {} port {} does not exist on node {}"
});
msg_fn!(msg_project_ogon_nonfinite(lang, field: &str) => {
    ru: "поле '{}' содержит недопустимое значение (NaN/Inf)",
    en: "field '{}' contains a non-finite value (NaN/Inf)"
});
msg_fn!(msg_scene_format_unknown(lang, path: &str) => {
    ru: "не удалось определить формат сцены '{}': ожидалось расширение .ogon или заголовок #!ogon",
    en: "could not determine scene format '{}': expected .ogon extension or #!ogon header"
});
msg_fn!(msg_location_path_empty(lang) => {
    ru: "путь файла локации пуст",
    en: "location file path is empty"
});
msg_fn!(msg_location_path_invalid(lang, path: &str) => {
    ru: "некорректный путь файла локации '{}'",
    en: "invalid location file path '{}'"
});
msg_fn!(msg_location_folder(lang, path: &str, error: &str) => {
    ru: "не удалось создать папку локации '{}': {}",
    en: "failed to create location folder '{}': {}"
});
msg_fn!(msg_location_validation(lang, error: &str) => {
    ru: "валидация native-сцены: {}",
    en: "native scene validation failed: {}"
});
msg_fn!(msg_location_serialize(lang, format: &str, error: &str) => {
    ru: "сериализация сцены {}: {}",
    en: "{} scene serialization failed: {}"
});
msg_fn!(msg_location_parse(lang, format: &str, error: &str) => {
    ru: "загрузка сцены {}: {}",
    en: "{} scene load failed: {}"
});
msg_fn!(msg_location_saved(lang, format: &str, path: &str) => {
    ru: "сохранено ({}): {}",
    en: "saved ({}): {}"
});
msg_fn!(msg_location_loaded(lang, format: &str, name: &str, count: usize) => {
    ru: "загружено '{}' ({} объектов, {})",
    en: "loaded '{}' ({} objects, {})"
});
msg_fn!(msg_json_unknown_field(lang, context: &str, key: &str) => {
    ru: "{}: неизвестное поле '{}'",
    en: "{}: unknown field '{}'"
});
msg_fn!(msg_json_missing_field(lang, context: &str, key: &str) => {
    ru: "{}: отсутствует поле '{}'",
    en: "{}: missing field '{}'"
});
msg_fn!(msg_json_out_of_range(lang, context: &str) => {
    ru: "{}: число вне диапазона f32",
    en: "{}: number out of f32 range"
});
msg_fn!(msg_json_array_len(lang, context: &str, expected: usize, got: usize) => {
    ru: "{}: ожидалось чисел {}, получено {}",
    en: "{}: expected {} numbers, got {}"
});
msg_fn!(msg_graph_nodes_limit(lang, count: usize, limit: usize) => {
    ru: "graph.nodes: узлов {} превышает лимит {}",
    en: "graph.nodes: {} nodes exceed limit {}"
});
msg_fn!(msg_graph_links_limit(lang, count: usize, limit: usize) => {
    ru: "graph.links: связей {} превышает лимит {}",
    en: "graph.links: {} links exceed limit {}"
});
msg_fn!(msg_graph_node_id_zero(lang) => {
    ru: "идентификатор узла графа должен быть ненулевым",
    en: "graph node id must be nonzero"
});
msg_fn!(msg_graph_node_id_duplicate(lang, id: u64) => {
    ru: "дублирующийся идентификатор узла графа {}",
    en: "duplicate graph node id {}"
});
msg_fn!(msg_graph_node_params_expected_object(lang) => {
    ru: "параметры узла графа: ожидался объект",
    en: "graph node parameters: expected object"
});
msg_fn!(msg_graph_node_unknown_param(lang, id: u64, name: &str) => {
    ru: "узел {}: неизвестный параметр '{}'",
    en: "node {}: unknown parameter '{}'"
});
msg_fn!(msg_graph_node_context(lang, id: u64, error: &str) => {
    ru: "узел {}: {}",
    en: "node {}: {}"
});
msg_fn!(msg_graph_node_missing_param(lang, id: u64, name: &str) => {
    ru: "узел {}: отсутствует параметр '{}'",
    en: "node {}: missing parameter '{}'"
});
msg_fn!(msg_graph_link_unknown_node(lang, id: u64) => {
    ru: "связь графа ссылается на неизвестный узел {}",
    en: "graph link references unknown node {}"
});
msg_fn!(msg_graph_link_context(lang, error: &str) => {
    ru: "связь графа: {}",
    en: "graph link: {}"
});
msg_fn!(msg_param_context(lang, node_id: u64, name: &str) => {
    ru: "узел {}: параметр '{}'",
    en: "node {} parameter '{}'"
});
msg_fn!(msg_param_bounds_float(lang, name: &str, min: f32, max: f32, value: f64) => {
    ru: "параметр '{}' должен быть в диапазоне {}..={}, получено {}",
    en: "parameter '{}' must be within {}..={}, got {}"
});
msg_fn!(msg_param_bounds_int(lang, name: &str, min: i64, max: i64, value: i64) => {
    ru: "параметр '{}' должен быть в диапазоне {}..={}, получено {}",
    en: "parameter '{}' must be within {}..={}, got {}"
});
msg_fn!(msg_param_bounds_unit(lang, name: &str, value: f64) => {
    ru: "параметр '{}' должен быть в диапазоне 0..=1, получено {}",
    en: "parameter '{}' must be within 0..=1, got {}"
});
msg_fn!(msg_param_rgb_unit(lang, name: &str) => {
    ru: "параметр '{}' должен быть RGB-вектором в диапазоне 0..=1",
    en: "parameter '{}' must be an RGB vector within 0..=1"
});
msg_fn!(msg_param_preset(lang, name: &str, presets: &str, value: &str) => {
    ru: "параметр '{}' должен быть одним из {}, получено '{}'",
    en: "parameter '{}' must be one of {}, got '{}'"
});
msg_fn!(msg_param_wrong_type(lang, name: &str, control: &str, actual: &str) => {
    ru: "параметр '{}' ожидает {}, получено {}",
    en: "parameter '{}' expects {}, got {}"
});
msg_fn!(msg_viewport_range(lang, field: &str, value: f32) => {
    ru: "{} {} вне диапазона",
    en: "{} {} is out of range"
});
msg_fn!(msg_viewport_target_range(lang) => {
    ru: "viewport.target вне диапазона",
    en: "viewport.target is out of range"
});
msg_fn!(msg_project_parameter_missing(lang, id: u64, name: &str) => {
    ru: "узел #{} не содержит параметра '{}'",
    en: "node #{} is missing parameter '{}'"
});
msg_fn!(msg_node_param_context(lang, id: u64, error: &str) => {
    ru: "узел #{}: {}",
    en: "node #{}: {}"
});

// SceneOutput kernel and evaluation messages.
msg_fn!(msg_scene_kernel_needs_params(lang) => {
    ru: "SceneOutput требует параметры узла и типизированные входы",
    en: "SceneOutput requires node parameters and typed inputs"
});
msg_fn!(msg_scene_kernel_inputs(lang) => {
    ru: "SceneOutput ожидает входы (текстура, число, число, вектор)",
    en: "SceneOutput expects (texture, number, number, vec3) inputs"
});
msg_fn!(msg_scene_kernel_nonfinite_numbers(lang) => {
    ru: "SceneOutput получил нечисловые числовые входы",
    en: "SceneOutput received non-finite numeric inputs"
});
msg_fn!(msg_scene_kernel_nonfinite_tint(lang) => {
    ru: "SceneOutput получил нечисловой оттенок",
    en: "SceneOutput received a non-finite tint"
});
msg_fn!(msg_scene_kernel_bool(lang, actual: &str) => {
    ru: "параметр SceneOutput 'visible' должен быть логическим, получено {}",
    en: "SceneOutput 'visible' must be bool, got {}"
});
msg_fn!(msg_scene_kernel_text(lang, actual: &str) => {
    ru: "параметр SceneOutput 'label' должен быть текстом, получено {}",
    en: "SceneOutput 'label' must be text, got {}"
});
msg_fn!(msg_scene_kernel_nonfinite_values(lang) => {
    ru: "SceneOutput получил нечисловые значения",
    en: "SceneOutput received non-finite numbers"
});
msg_fn!(msg_scene_output_summary(lang, label: &str, tex_w: u32, tex_h: u32, visible: &str, speed: f64, brightness: f64, r: f32, g: f32, b: f32) => {
    ru: "{}: текстура {}x{}, видимость={}, скорость={:.2}, яркость={:.2}, оттенок=({:.2},{:.2},{:.2})",
    en: "{}: tex {}x{}, visible={}, speed={:.2}, brightness={:.2}, tint=({:.2},{:.2},{:.2})"
});
msg_fn!(msg_execution_nonfinite_params(lang) => {
    ru: "выполнение получило нечисловые параметры сцены",
    en: "execution produced non-finite scene parameters"
});

// App / dock / content browser messages.
msg_fn!(msg_dock_drag_moved(lang, from: &str, to: &str) => {
    ru: "вкладка '{}' перемещена в '{}'",
    en: "moved tab '{}' into '{}'"
});
msg_fn!(msg_dock_floated(lang, title: &str) => {
    ru: "панель '{}' откреплена",
    en: "floated panel '{}'"
});
msg_fn!(msg_dock_docked(lang, title: &str, target: &str) => {
    ru: "панель '{}' закреплена в '{}'",
    en: "docked panel '{}' into '{}'"
});
msg_fn!(msg_3d_scene_unavailable(lang) => {
    ru: "3D-сцена недоступна",
    en: "3D scene is unavailable"
});
msg_fn!(msg_ui_submit_failed(lang, error: &str) => {
    ru: "ошибка отправки UI: {} (закройте окно для выхода)",
    en: "UI submission failed: {} (close the window to exit)"
});
msg_fn!(msg_content_missing(lang, path: &str) => {
    ru: "папка ресурсов '{}' не найдена; показаны только встроенные ассеты",
    en: "content folder '{}' not found; showing built-in assets only"
});
msg_fn!(msg_content_not_configured(lang) => {
    ru: "папка ресурсов не задана; показаны только встроенные ассеты",
    en: "content folder not configured; showing built-in assets only"
});
msg_fn!(msg_content_folder_detail(lang, path: &str) => {
    ru: "папка: {}",
    en: "folder: {}"
});
msg_fn!(msg_content_file_detail(lang, bytes: u64, path: &str) => {
    ru: "{} байт · {}",
    en: "{} bytes · {}"
});
msg_fn!(msg_content_apply_file(lang, name: &str, kind: &str, detail: &str) => {
    ru: "ресурс '{}' ({}) — файл: {} (предпросмотр не загружен; используйте внешний загрузчик)",
    en: "content '{}' ({}) is a file entry: {} (preview not loaded; use an external loader)"
});
msg_fn!(msg_mesh_shape_changed(lang, shape: &str) => {
    ru: "форма сетки -> {}",
    en: "mesh shape -> {}"
});
msg_fn!(msg_texture_preview_changed(lang, preview: &str) => {
    ru: "предпросмотр текстуры -> {}",
    en: "texture preview -> {}"
});
msg_fn!(msg_material_preview_changed(lang) => {
    ru: "предпросмотр текстуры -> выход графа; материал вьюпорта следует оттенку/яркости",
    en: "texture preview -> Graph output; viewport material follows tint/brightness"
});
msg_fn!(msg_sample_graph_from_example(lang) => {
    ru: "пример графа восстановлен из ExampleGraph",
    en: "sample graph reset from ExampleGraph"
});
msg_fn!(msg_dock_layout_reset(lang) => {
    ru: "раскладка восстановлена по умолчанию",
    en: "dock layout reset to DefaultDockLayout"
});
msg_fn!(msg_workspace_switched(lang, name: &str) => {
    ru: "рабочее пространство: {}",
    en: "workspace: {}"
});
msg_fn!(msg_unknown_workspace(lang, text: &str) => {
    ru: "неизвестное рабочее пространство '{}'",
    en: "unknown workspace '{}'"
});
/// Localized message for bottom strip collapse/expand.
#[must_use]
pub fn msg_bottom_panel_state(lang: Lang, collapsed: bool) -> String {
    match (lang, collapsed) {
        (Lang::Ru, true) => "нижняя панель свёрнута".to_string(),
        (Lang::Ru, false) => "нижняя панель развёрнута".to_string(),
        (Lang::En, true) => "bottom panel collapsed".to_string(),
        (Lang::En, false) => "bottom panel expanded".to_string(),
    }
}
msg_fn!(msg_viewport_tool_changed(lang, tool: &str) => {
    ru: "инструмент вьюпорта: {}",
    en: "viewport tool: {}"
});
msg_fn!(msg_viewport_space_changed(lang, space: &str) => {
    ru: "система координат: {}",
    en: "transform space: {}"
});
msg_fn!(msg_outliner_selected(lang, label: &str) => {
    ru: "выбрано: {}",
    en: "selected: {}"
});
msg_fn!(msg_outliner_visibility(lang, label: &str, state: &str) => {
    ru: "{}: {}",
    en: "{}: {}"
});
msg_fn!(msg_pick_cleared(lang) => {
    ru: "выбор снят",
    en: "selection cleared"
});
msg_fn!(msg_object_transformed(lang, id: &str) => {
    ru: "объект изменён: {}",
    en: "object edited: {}"
});
msg_fn!(msg_viewport_drag_cancelled(lang) => {
    ru: "трансформация отменена (Esc)",
    en: "transform cancelled (Esc)"
});
msg_fn!(msg_viewport_focus(lang, label: &str) => {
    ru: "камера наведена на {}",
    en: "camera focused on {}"
});
msg_fn!(msg_viewport_focus_none(lang) => {
    ru: "нечего фокусировать: объект не выбран",
    en: "nothing to focus: no object selected"
});
msg_fn!(msg_value_non_finite(lang) => {
    ru: "значение должно быть конечным (не NaN/Inf)",
    en: "value must be finite (not NaN/Inf)"
});
msg_fn!(msg_scale_range(lang, min: f32, max: f32, value: f32) => {
    ru: "масштаб должен быть в {:.1}..={:.1}, получено {:.2}",
    en: "scale must be in {:.1}..={:.1}, got {:.2}"
});
msg_fn!(msg_transform_invalid(lang) => {
    ru: "некорректная трансформация объекта",
    en: "invalid object transform"
});
msg_fn!(msg_no_object_selected(lang) => {
    ru: "объект не выбран",
    en: "no object selected"
});
msg_fn!(msg_viewport_mode_changed(lang, mode: &str) => {
    ru: "режим вьюпорта: {}",
    en: "viewport mode: {}"
});

// Command history / undo-redo messages.
msg_fn!(msg_history_undone(lang, id: u64, label: &str) => {
    ru: "отменено действие #{}: {}",
    en: "undone action #{}: {}"
});
msg_fn!(msg_history_redone(lang, id: u64, label: &str) => {
    ru: "повторено действие #{}: {}",
    en: "redone action #{}: {}"
});
msg_fn!(msg_history_nothing_undo(lang) => {
    ru: "нечего отменить",
    en: "nothing to undo"
});
msg_fn!(msg_history_nothing_redo(lang) => {
    ru: "нечего повторить",
    en: "nothing to redo"
});
msg_fn!(msg_history_error(lang, action: &str, error: &str) => {
    ru: "{}: {}",
    en: "{}: {}"
});
// Batch messages are used by composite editor UI gestures.
msg_fn!(msg_history_batch_committed(lang, id: u64, ops: usize) => {
    ru: "группа изменений #{} зафиксирована (операций: {})",
    en: "edit group #{} committed ({} operation(s))"
});
msg_fn!(msg_history_batch_cancelled(lang) => {
    ru: "группа изменений отменена",
    en: "edit group cancelled"
});

// Rigging messages.
msg_fn!(msg_rigging_error(lang, error: &str) => {
    ru: "ошибка риггинга: {}",
    en: "rigging error: {}"
});
msg_fn!(msg_rigging_validate_ok(lang, joints: usize, weighted: usize) => {
    ru: "риггинг проверен · суставов: {}, вершин с весами: {}",
    en: "rigging validated · joints: {}, weighted vertices: {}"
});
msg_fn!(msg_rigging_chain_added(lang, count: usize) => {
    ru: "добавлена цепочка суставов: {}",
    en: "added joint chain: {}"
});
msg_fn!(msg_rigging_weights_assigned(lang, vertex: usize) => {
    ru: "назначены веса вершины {}",
    en: "assigned weights for vertex {}"
});
msg_fn!(msg_rigging_weights_painted(lang, vertex: usize, joint: usize) => {
    ru: "покрашена вершина {} (сустав {})",
    en: "painted vertex {} (joint {})"
});
msg_fn!(msg_rigging_normalized(lang, changed: bool) => {
    ru: "веса нормализованы: {}",
    en: "weights normalized: {}"
});
msg_fn!(msg_rigging_auto_weights(lang, count: usize) => {
    ru: "авто-веса назначены · вершин: {}",
    en: "auto weights assigned · vertices: {}"
});
msg_fn!(msg_rigging_weights_cleared(lang, vertex: usize) => {
    ru: "веса вершины {} очищены",
    en: "weights cleared for vertex {}"
});
msg_fn!(msg_rigging_limits_toggled(lang, joint: usize, enabled: bool) => {
    ru: "лимиты сустава #{}: {}",
    en: "joint #{} limits: {}"
});
msg_fn!(msg_rigging_preview_ok(lang, source: &str, checksum: u64) => {
    ru: "превью скиннинга собрано: {} (хеш {:016x})",
    en: "skinning preview built: {} (hash {:016x})"
});
msg_fn!(msg_rigging_preview_native_loaded(lang, path: &str, checksum: u64) => {
    ru: "native-ассет загружен: {} (хеш {:016x})",
    en: "native asset loaded: {} (hash {:016x})"
});
msg_fn!(msg_rigging_preview_error(lang, error: &str) => {
    ru: "ошибка превью скиннинга: {}",
    en: "skinning preview error: {}"
});

// Ragdoll preview messages.
msg_fn!(msg_ragdoll_started(lang, joints: usize, bodies: usize) => {
    ru: "Ragdoll запущен: суставов {}, тел {}",
    en: "Ragdoll started: joints {}, bodies {}"
});
msg_fn!(msg_ragdoll_reset(lang) => {
    ru: "Ragdoll сброшен",
    en: "Ragdoll reset"
});
msg_fn!(msg_ragdoll_step(lang, steps: u64, time_s: f32) => {
    ru: "Ragdoll шаг: {}, t={:.3} c",
    en: "Ragdoll step: {}, t={:.3} s"
});
msg_fn!(msg_ragdoll_impulse(lang, joint: usize) => {
    ru: "Импульс применён к суставу #{}",
    en: "Impulse applied to joint #{}"
});
msg_fn!(msg_ragdoll_saved(lang, path: &str) => {
    ru: "Состояние ragdoll сохранено: {}",
    en: "Ragdoll state saved: {}"
});
msg_fn!(msg_ragdoll_loaded(lang, path: &str) => {
    ru: "Состояние ragdoll загружено: {}",
    en: "Ragdoll state loaded: {}"
});
msg_fn!(msg_ragdoll_error(lang, error: &str) => {
    ru: "Ошибка ragdoll: {}",
    en: "Ragdoll error: {}"
});

// LAN location session messages.
msg_fn!(msg_session_host_started(lang, addrs: &str, port: u16, revision: u64) => {
    ru: "Хост сессии: LAN {}:{} · ревизия {}",
    en: "Session host: LAN {}:{} · revision {}"
});
msg_fn!(msg_session_invite(lang, invite: &str) => {
    ru: "Invite сессии: {}",
    en: "Session invite: {}"
});
msg_fn!(msg_session_guest_connecting(lang, host: &str) => {
    ru: "подключение к хосту сессии {}…",
    en: "connecting to session host {}…"
});
msg_fn!(msg_session_connected(lang, revision: u64) => {
    ru: "сессия: подключено · ревизия {}",
    en: "session: connected · revision {}"
});
msg_fn!(msg_session_resynced(lang, revision: u64) => {
    ru: "сессия: синхронизировано · ревизия {}",
    en: "session: resynchronized · revision {}"
});
msg_fn!(msg_session_disconnected(lang, reason: &str) => {
    ru: "сессия: соединение потеряно ({})",
    en: "session: disconnected ({})"
});
msg_fn!(msg_session_stopped(lang) => {
    ru: "сессия остановлена",
    en: "session stopped"
});
msg_fn!(msg_session_reconnected(lang, revision: u64) => {
    ru: "сессия: переподключено · ревизия {}",
    en: "session: reconnected · revision {}"
});
msg_fn!(msg_session_leave_sent(lang) => {
    ru: "сессия: отправлено Leave хосту",
    en: "session: Leave sent to host"
});
msg_fn!(msg_session_host_notified(lang) => {
    ru: "сессия: участники уведомлены (Leave)",
    en: "session: peers notified (Leave)"
});
msg_fn!(msg_session_panel_scan(lang, port: u16) => {
    ru: "поиск хостов в LAN запущен (UDP {})",
    en: "LAN host discovery started (UDP {})"
});
msg_fn!(msg_session_panel_listener_failed(lang, detail: &str) => {
    ru: "LAN discovery недоступен: {}",
    en: "LAN discovery unavailable: {}"
});
msg_fn!(msg_session_panel_no_host(lang) => {
    ru: "хост не выбран — выберите строку из списка",
    en: "no host selected — pick a host from the list"
});
msg_fn!(msg_session_peer_detail(lang, name: &str, role: &str, workspace_label: &str, workspace: &str, selection_label: &str, selection: &str) => {
    ru: "{} ({}) · {}: {} · {}: {}",
    en: "{} ({}) · {}: {} · {}: {}"
});
msg_fn!(msg_session_listening(lang, port: u16) => {
    ru: "поиск в LAN активен (UDP {})",
    en: "LAN discovery active (UDP {})"
});
msg_fn!(msg_session_lease_busy(lang, object_id: &str, holder: &str) => {
    ru: "занято: {} — {}",
    en: "busy: {} — {}"
});
msg_fn!(msg_session_announce_failed(lang, detail: &str) => {
    ru: "LAN-анонс недоступен: {}",
    en: "LAN announcement unavailable: {}"
});
msg_fn!(msg_session_host_open(lang, addrs: &str, port: u16) => {
    ru: "Сессия открыта · LAN: {}:{} · ожидание гостя",
    en: "Session open · LAN: {}:{} · waiting for guest"
});
msg_fn!(msg_session_announce(lang, port: u16) => {
    ru: "LAN-анонс: UDP {}",
    en: "LAN announce: UDP {}"
});
msg_fn!(msg_session_guest_host_label(lang, host: &str) => {
    ru: "хост: {}",
    en: "host: {}"
});
msg_fn!(msg_session_host_only(lang) => {
    ru: "доступно только хосту сессии",
    en: "available only to the session host"
});

msg_fn!(msg_session_review_too_long(lang, max: usize) => {
    ru: "Комментарий слишком длинный (макс. {} байт)",
    en: "Comment is too long (max {} bytes)"
});
msg_fn!(msg_session_review_too_many(lang, max: usize) => {
    ru: "Слишком много комментариев (макс. {})",
    en: "Too many comments (max {})"
});
msg_fn!(msg_session_review_invalid_path(lang, path: &str) => {
    ru: "Некорректный путь файла ревью: '{}'",
    en: "Review file path is invalid: '{}'"
});
msg_fn!(msg_session_review_read_failed(lang, path: &str, detail: &str) => {
    ru: "Не удалось прочитать ревью '{}': {}",
    en: "Failed to read review '{}': {}"
});
msg_fn!(msg_session_object_busy(lang, object_id: &str, holder: &str) => {
    ru: "объект '{}' занят: {}",
    en: "object '{}' is busy: {}"
});
msg_fn!(msg_session_lease_expired(lang, object_id: &str) => {
    ru: "аренда объекта '{}' истекла — изменение отменено",
    en: "lease for object '{}' expired — edit rolled back"
});
msg_fn!(msg_session_remote_commit(lang, author: &str, revision: u64) => {
    ru: "изменение от {} · ревизия {}",
    en: "edit by {} · revision {}"
});
msg_fn!(msg_session_document_replaced(lang, revision: u64) => {
    ru: "сцена заменена хостом · ревизия {}",
    en: "scene replaced by host · revision {}"
});
msg_fn!(msg_session_rejected(lang, detail: &str) => {
    ru: "сессия отклонила изменение: {}",
    en: "session rejected the edit: {}"
});
msg_fn!(msg_session_reject_stale(lang) => {
    ru: "устаревшая ревизия; сцена синхронизирована",
    en: "stale revision; scene resynchronized"
});
msg_fn!(msg_session_reject_permission(lang) => {
    ru: "недостаточно прав для изменения",
    en: "insufficient permissions for this edit"
});
msg_fn!(msg_session_snapshot_rejected(lang, detail: &str) => {
    ru: "ошибка приёма снапшота сцены: {}",
    en: "scene snapshot transfer failed: {}"
});
msg_fn!(msg_session_peer_joined(lang, name: &str) => {
    ru: "участник подключился: {}",
    en: "peer joined: {}"
});
msg_fn!(msg_session_peer_left(lang, name: &str, reason: &str) => {
    ru: "участник отключился: {} ({})",
    en: "peer left: {} ({})"
});
msg_fn!(msg_session_autosaved(lang, path: &str, revision: u64) => {
    ru: "автосохранение сцены (ревизия {}): {}",
    en: "scene autosaved (revision {}): {}"
});
msg_fn!(msg_session_autosave_failed(lang, error: &str) => {
    ru: "ошибка автосохранения сцены: {}",
    en: "scene autosave failed: {}"
});
msg_fn!(msg_session_saved_by_host(lang, version: u64) => {
    ru: "сцену сохраняет хост (ревизия {})",
    en: "the host saves the scene (revision {})"
});
msg_fn!(msg_session_guest_save_host(lang) => {
    ru: "сохранение выполняет хост; используйте «Сохранить как» для своей копии",
    en: "the host performs saving; use Save As for your own copy"
});
msg_fn!(msg_session_saved_manual(lang, path: &str, revision: u64) => {
    ru: "сцена сохранена хостом (ревизия {}): {}",
    en: "scene saved by host (revision {}): {}"
});
msg_fn!(msg_session_undo_done(lang, kind: &str) => {
    ru: "отменено своё действие: {}",
    en: "undone own action: {}"
});
msg_fn!(msg_session_redo_done(lang, kind: &str) => {
    ru: "повторено своё действие: {}",
    en: "redone own action: {}"
});
msg_fn!(msg_session_op_transform(lang) => {
    ru: "трансформация объекта",
    en: "object transform"
});
msg_fn!(msg_session_op_config(lang) => {
    ru: "параметры объекта",
    en: "object parameters"
});
msg_fn!(msg_session_op_other(lang) => {
    ru: "операция локации",
    en: "location operation"
});
msg_fn!(msg_session_pending_lease(lang) => {
    ru: "ожидание подтверждения аренды",
    en: "waiting for lease confirmation"
});
msg_fn!(msg_session_status_host(lang, peers: usize, revision: u64, addrs: &str, port: u16) => {
    ru: "сессия: хост · участников {} · рев {} · {}:{}",
    en: "session: host · peers {} · rev {} · {}:{}"
});
msg_fn!(msg_session_status_guest(lang, peers: usize, revision: u64, rtt: &str, host: &str) => {
    ru: "сессия: гость · участников {} · рев {} · rtt {} · {}",
    en: "session: guest · peers {} · rev {} · rtt {} · {}"
});
msg_fn!(msg_session_status_guest_offline(lang, peers: usize, revision: u64, host: &str) => {
    ru: "сессия: гость (нет связи) · участников {} · рев {} · {}",
    en: "session: guest (offline) · peers {} · rev {} · {}"
});
msg_fn!(msg_session_err_name_empty(lang) => {
    ru: "имя участника пустое",
    en: "participant name is empty"
});
msg_fn!(msg_session_err_name_too_long(lang, len: usize, max: usize) => {
    ru: "имя участника {} байт превышает лимит {}",
    en: "participant name is {} bytes, limit {}"
});
msg_fn!(msg_session_err_name_control(lang) => {
    ru: "имя участника содержит управляющий символ",
    en: "participant name contains a control character"
});
msg_fn!(msg_session_err_invalid_port(lang, port: u16) => {
    ru: "некорректный порт сессии: {}",
    en: "invalid session port: {}"
});
msg_fn!(msg_session_err_invalid_address(lang, detail: &str) => {
    ru: "некорректный адрес хоста сессии: {}",
    en: "invalid session host address: {}"
});
msg_fn!(msg_session_err_bind(lang, detail: &str) => {
    ru: "не удалось открыть UDP-сокет сессии: {}",
    en: "failed to bind the session UDP socket: {}"
});
msg_fn!(msg_session_err_already(lang) => {
    ru: "сессия уже запущена",
    en: "session is already running"
});
msg_fn!(msg_session_err_not_in_session(lang) => {
    ru: "сессия не запущена",
    en: "no session is running"
});
msg_fn!(msg_session_err_host_only(lang) => {
    ru: "операция доступна только хосту сессии",
    en: "operation is allowed only for the session host"
});
msg_fn!(msg_session_err_no_scene(lang) => {
    ru: "сцена локации отсутствует",
    en: "location scene is missing"
});
msg_fn!(msg_session_err_scene(lang, detail: &str) => {
    ru: "некорректная сцена сессии: {}",
    en: "invalid session scene: {}"
});
msg_fn!(msg_session_err_collab(lang, detail: &str) => {
    ru: "ошибка сессии: {}",
    en: "session error: {}"
});
msg_fn!(msg_session_err_op(lang, detail: &str) => {
    ru: "операция локации отклонена: {}",
    en: "location operation rejected: {}"
});
msg_fn!(msg_session_err_permission(lang) => {
    ru: "недостаточно прав для действия в сессии",
    en: "insufficient permissions for this session action"
});
msg_fn!(msg_session_err_not_connected(lang) => {
    ru: "нет подключения к сессии",
    en: "session is not connected"
});
msg_fn!(msg_session_err_lease_denied(lang, object_id: &str, holder: &str) => {
    ru: "объект '{}' занят участником {}",
    en: "object '{}' is leased by {}"
});
msg_fn!(msg_session_err_preview_too_large(lang, size: usize, limit: usize) => {
    ru: "preview {} байт превышает лимит {}",
    en: "preview {} bytes exceeds limit {}"
});
msg_fn!(msg_session_err_invalid_operation(lang, detail: &str) => {
    ru: "недопустимая операция сессии: {}",
    en: "invalid session operation: {}"
});

// Scene diagnostics.
msg_fn!(msg_scene_recovered(lang) => {
    ru: "3D-вьюпорт восстановлен",
    en: "3D viewport recovered"
});
msg_fn!(msg_with_error(lang, prefix: &str, error: &str) => {
    ru: "{}: {}",
    en: "{}: {}"
});
msg_fn!(msg_dock_layout_context(lang, error: &str) => {
    ru: "раскладка: {}",
    en: "dock layout: {}"
});

/// Display label for a graph port key (persisted/internal keys stay English).
#[must_use]
pub fn port_label(lang: Lang, name: &str) -> &str {
    let s = lang.s();
    match name {
        "input" => s.port_input,
        "output" => s.port_output,
        "value" => s.port_value,
        "texture" => s.port_texture,
        "speed" => s.port_speed,
        "brightness" => s.port_brightness,
        "tint" => s.port_tint,
        "summary" => s.port_summary,
        other => other,
    }
}

/// Display label for a graph port data type (internal type names stay English).
#[must_use]
pub fn type_label(lang: Lang, data_type: &str) -> &str {
    let s = lang.s();
    match data_type {
        "number" => s.type_number,
        "integer" => s.type_integer,
        "vec3" => s.type_vec3,
        "bool" => s.type_bool,
        "texture" => s.type_texture,
        "text" => s.type_text,
        other => other,
    }
}

/// Display label for an inspector parameter key (persisted keys stay English).
#[must_use]
pub fn param_label(lang: Lang, name: &str) -> &str {
    let s = lang.s();
    match name {
        "value" => s.param_value,
        "gain" => s.param_gain,
        "width" => s.param_width,
        "height" => s.param_height,
        "cellsX" => s.param_cells_x,
        "cellsY" => s.param_cells_y,
        "seed" => s.param_seed,
        "octaves" => s.param_octaves,
        "scale" => s.param_scale,
        "persistence" => s.param_persistence,
        "visible" => s.param_visible,
        "label" => s.param_label,
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_translated_string_is_non_empty_in_both_locales() {
        assert!(ALL_STRINGS.len() > 150);
        for (field, ru, en) in ALL_STRINGS {
            assert!(!ru.trim().is_empty(), "empty RU string for {field}");
            assert!(!en.trim().is_empty(), "empty EN string for {field}");
        }
    }

    #[test]
    fn russian_is_default_and_english_is_switchable() {
        assert_eq!(Lang::default(), Lang::Ru);
        assert_eq!(Lang::Ru.as_str(), "ru");
        assert_eq!(Lang::En.as_str(), "en");
        assert_eq!(Lang::Ru.toggled(), Lang::En);
        assert_eq!(Lang::En.toggled(), Lang::Ru);
        assert_eq!(Lang::parse("ru").unwrap(), Lang::Ru);
        assert_eq!(Lang::parse("en").unwrap(), Lang::En);
        assert!(Lang::parse("fr").is_err());
        assert!(Lang::parse("").is_err());
        assert_eq!(Lang::Ru.s().panel_viewport, "Вьюпорт");
        assert_eq!(Lang::En.s().panel_viewport, "Viewport");
        assert_eq!(Lang::Ru.s().cmd_quit, "Выход");
        assert_eq!(Lang::En.s().cmd_quit, "Quit");
    }

    #[test]
    fn representative_messages_are_localized() {
        assert_eq!(msg_added_node(Lang::Ru, 3, "Шум"), "добавлен узел #3 'Шум'");
        assert_eq!(
            msg_added_node(Lang::En, 3, "Noise"),
            "added node #3 'Noise'"
        );
        for lang in Lang::ALL {
            assert!(!editor_ready(lang, 1280, 800, 6, "test").is_empty());
            assert!(!msg_scene_kernel_nonfinite_numbers(lang).is_empty());
            assert!(!msg_ui_submit_failed(lang, "boom").is_empty());
        }
        assert_eq!(port_label(Lang::Ru, "input"), "вход");
        assert_eq!(port_label(Lang::En, "input"), "input");
        assert_eq!(port_label(Lang::Ru, "неизвестный"), "неизвестный");
        assert_eq!(type_label(Lang::Ru, "number"), "число");
        assert_eq!(type_label(Lang::Ru, "vec3"), "вектор");
        assert_eq!(param_label(Lang::Ru, "cellsX"), "ячеек по X");
        assert_eq!(param_label(Lang::En, "cellsX"), "cells X");
    }
}
