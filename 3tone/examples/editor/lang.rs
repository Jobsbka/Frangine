//! Compact localization layer for the editor and demo UI.
//!
//! Russian is the default and primary locale; English is available as an
//! optional secondary locale. Internal identifiers, JSON keys, persisted dock
//! names, node kinds, parameter keys and file names stay language-independent;
//! only user-visible labels and messages pass through this module.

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

    /// Stable persisted locale code used in project JSON.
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
        #[cfg(test)]
        pub(crate) const ALL_STRINGS: &[(&str, &str, &str)] = &[
            $((stringify!($field), $ru, $en),)*
        ];
    };
}

define_strings! {
    // Window / toolbar / panels.
    win_title: ("3Tone Редактор", "3Tone Editor"),
    panel_viewport: ("Вьюпорт", "Viewport"),
    panel_node_graph: ("Граф узлов", "Node Graph"),
    panel_inspector: ("Инспектор", "Inspector"),
    panel_console: ("Консоль", "Console"),
    panel_content: ("Ресурсы", "Content"),
    panel_profiler: ("Профайлер", "Profiler"),
    panel_location: ("Локация", "Location"),
    panel_fallback: ("панель", "panel"),
    toggle_viewport: ("Вид", "View"),
    toggle_node_graph: ("Граф", "Graph"),
    toggle_inspector: ("Инсп", "Insp"),
    toggle_console: ("Конс", "Cons"),
    toggle_content: ("Рес", "Cont"),
    toggle_profiler: ("Проф", "Prof"),
    toggle_location: ("Лок", "Loc"),
    cmd_new: ("Создать", "New"),
    cmd_open: ("Открыть", "Open"),
    cmd_save: ("Сохранить", "Save"),
    cmd_validate: ("Проверить", "Validate"),
    cmd_run: ("Запуск", "Run"),
    cmd_stop: ("Стоп", "Stop"),
    cmd_pause: ("Пауза", "Pause"),
    cmd_resume: ("Продолжить", "Resume"),
    cmd_step: ("Шаг", "Step"),
    cmd_theme: ("Тема", "Theme"),
    cmd_quit: ("Выход", "Quit"),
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
    default_summary: ("ещё не выполнялось", "not executed yet"),
    content_dir_none: ("(нет)", "(none)"),
    default_project_name: ("project.json", "project.json"),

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
    viewport_header: (
        "3D-вьюпорт · освещение GL · рендерер",
        "3D Viewport · lit GL · Renderer"
    ),
    viewport_controls: (
        "ЛКМ орбита · ПКМ/СКМ панорама · колесо масштаб · WASD/стрелки",
        "LMB orbit · RMB/MMB pan · wheel zoom · WASD/arrows"
    ),
    viewport_mesh: ("сетка", "mesh"),
    viewport_tex: ("текстура", "tex"),
    viewport_speed: ("скорость", "speed"),
    viewport_visible: ("видимость", "visible"),
    viewport_phase: ("фаза", "phase"),
    viewport_yes: ("да", "yes"),
    viewport_no: ("нет", "no"),
    playback_running: ("воспроизведение: выполняется", "playback: running"),
    playback_paused: (
        "воспроизведение: пауза (шаг сдвигает)",
        "playback: paused (step advances)"
    ),
    playback_stopped: ("воспроизведение: остановлено", "playback: stopped"),
    location_title: ("Локация / Environment kit", "Location / Environment kit"),
    location_toggle_on: ("Показать локацию", "Show location"),
    location_toggle_off: ("Скрыть локацию", "Hide location"),
    location_generate: ("Сгенерировать", "Generate"),
    location_save: ("Сохранить JSON", "Save JSON"),
    location_load: ("Загрузить JSON", "Load JSON"),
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

    // Node graph and inspector.
    minimap: ("МИНИКАРТА", "MINIMAP"),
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
    inspector_help: (
        "Выберите узел или связь в «Графе узлов» либо элемент в «Ресурсах». \
Инструменты: Создать/Открыть/Сохранить, Проверить, Запуск/Стоп, Пауза, Шаг, Тема, Выход. \
Клавиши: Ctrl+S сохранить, Ctrl+L загрузить, Ctrl+N новый, F5 проверить и запустить, \
Пробел пауза, Delete удалить выбранное, Tab/1..6 фокус панелей, 7 тема, Esc отмена/выход. \
Граф: ЛКМ выбор/перетаскивание, рамка на пустом месте, тянуть выходной порт ко входному, \
ПКМ/СКМ панорама, колесо масштаб. Вьюпорт: ЛКМ орбита, ПКМ/СКМ панорама, колесо масштаб, WASD/стрелки.",
        "Select a node or link in the Node Graph, or an item in Content. \
Toolbar: New/Open/Save, Validate, Run/Stop, Pause, Step, Theme, Quit. \
Keys: Ctrl+S save, Ctrl+L load, Ctrl+N new, F5 validate+run, Space pause, \
Delete remove selection, Tab/1..6 focus panels, 7 theme, Esc cancel/quit. \
Graph: LMB select/drag, marquee on empty canvas, drag output port to input port, \
RMB/MMB pan, wheel zoom. Viewport: LMB orbit, RMB/MMB pan, wheel zoom, WASD/arrows."
    ),
    inspector_project_file: ("файл проекта", "project file"),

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
    err_serialize_project: ("сериализация проекта", "serialize project"),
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
msg_fn!(msg_new_project(lang) => {
    ru: "Новый проект: восстановлены пример графа и раскладка по умолчанию",
    en: "New project: sample graph and default dock layout restored"
});
msg_fn!(msg_sample_graph_reset(lang) => {
    ru: "пример графа сброшен",
    en: "sample graph reset"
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
msg_fn!(msg_json_field(lang, key: &str, error: &str) => {
    ru: "поле JSON проекта '{}': {}",
    en: "project JSON field '{}': {}"
});
msg_fn!(msg_json_expected_object(lang, context: &str) => {
    ru: "{}: ожидался JSON-объект",
    en: "{}: expected JSON object"
});
msg_fn!(msg_json_unknown_field(lang, context: &str, key: &str) => {
    ru: "{}: неизвестное поле '{}'",
    en: "{}: unknown field '{}'"
});
msg_fn!(msg_json_missing_field(lang, context: &str, key: &str) => {
    ru: "{}: отсутствует поле '{}'",
    en: "{}: missing field '{}'"
});
msg_fn!(msg_json_expected_number(lang, context: &str) => {
    ru: "{}: ожидалось конечное число",
    en: "{}: expected finite number"
});
msg_fn!(msg_json_out_of_range(lang, context: &str) => {
    ru: "{}: число вне диапазона f32",
    en: "{}: number out of f32 range"
});
msg_fn!(msg_json_expected_u64(lang, context: &str) => {
    ru: "{}: ожидалось неотрицательное целое",
    en: "{}: expected non-negative integer"
});
msg_fn!(msg_json_expected_bool(lang, context: &str) => {
    ru: "{}: ожидалось логическое значение",
    en: "{}: expected boolean"
});
msg_fn!(msg_json_expected_string(lang, context: &str) => {
    ru: "{}: ожидалась строка",
    en: "{}: expected string"
});
msg_fn!(msg_json_expected_array(lang, context: &str, count: usize) => {
    ru: "{}: ожидался массив из {} чисел",
    en: "{}: expected array of {} numbers"
});
msg_fn!(msg_json_array_len(lang, context: &str, expected: usize, got: usize) => {
    ru: "{}: ожидалось чисел {}, получено {}",
    en: "{}: expected {} numbers, got {}"
});
msg_fn!(msg_json_expected_array_plain(lang, context: &str) => {
    ru: "{}: ожидался массив",
    en: "{}: expected array"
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
msg_fn!(msg_graph_link_port_out_of_range(lang, which: &str) => {
    ru: "graph link {} вне диапазона",
    en: "graph link {} is out of range"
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
msg_fn!(msg_param_integer_range(lang, context: &str) => {
    ru: "{}: целое вне диапазона",
    en: "{}: integer out of range"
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
// Batch messages are used by the editor tooling batch API (wired to tests
// ahead of composite UI gestures).
msg_fn!(#[allow(dead_code)] msg_history_batch_committed(lang, id: u64, ops: usize) => {
    ru: "группа изменений #{} зафиксирована (операций: {})",
    en: "edit group #{} committed ({} operation(s))"
});
msg_fn!(#[allow(dead_code)] msg_history_batch_cancelled(lang) => {
    ru: "группа изменений отменена",
    en: "edit group cancelled"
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

/// Display label for an inspector parameter key (JSON keys stay English).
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
