# EDITOR-001 — Универсальный GUI-редактор 3Tone с инструментарием разработчика

Статус: done (принято 30.12.2026 после ревью и живого запуска; полные гейты —
в конце смены). Получено: 2026-12-30 15:31 GMT+3. Возвращено: 2026-12-30
15:51 GMT+3. Длительность (факт): 20 мин (платный субагент).

## Результат приёмки (EDITOR-001)
- `3tone/examples/editor/{main,app,model,scene,text}.rs`: запускаемый GUI
  `cargo run --example editor` (1280×800; `THREETONE_EDITOR_MAX_FRAMES` для
  smoke; нативный цикл, штатный выход окно/Esc/Quit; тёмная/светлая тема).
  - Toolbar: New/Open/Save, Validate, Run/Stop, Pause/Step, Theme, Quit,
    переключатели панелей; статус-бар: FPS/ms, выбранный узел/связь/ассет,
    zoom, тема, статус, имя проекта/dirty.
  - Dock-панели (`ui_dock`/`ui_dock_ui`): Viewport, Node Graph, Inspector,
    Console, Content, Profiler — табы, drag-to-move/float, splitter-resize,
    закрытие `x`, открытие из toolbar/1..6/Tab; добавлен
    `DockUiState::layout_mut()` (с сохранением инвариантов).
  - Viewport: реальный 3D-рендер (процедурные cube/sphere/plane с нормалями,
    TextureAsset из выхода графа/чекер-фолбэк, Material upload/release при
    изменении tint/brightness, `Camera::set_perspective/look_at`,
    SetViewport/Clear/DrawIndexed, восстановление viewport; орбита ЛКМ,
    pan ПКМ/СКМ, zoom колесом, WASD/стрелки, Home; параметры графа влияют на
    скорость/яркость/цвет/видимость/текстуру/меш live; ошибки GL/upload — в
    Console, не паника).
  - Node Graph: `NodeEditor::build_draw_list` (+3 теста в `ui_node_editor.rs`:
    сетка, Bezier-связи по типам, узлы/порты/заголовки, выделение, marquee,
    link-drag preview, minimap, clip); sample-граф 8 узлов / 6 связей
    (ConstantFloat/ConstantVec3/Gain/CheckerTexture/NoiseTexture/SceneOutput;
    типы number/vec3/texture); select/drag/marquee/link-drag connect/
    disconnect/delete/Add Node/Auto Layout/Reset Graph; Validate/Run через
    реальные `Graph`/`Executor`/`Value`/`register_core_kernels` + свой
    SceneOutput kernel; ошибки типов/циклов/self — в Console.
  - Inspector (свойства узла/связи/ассета, слайдеры/чекбоксы/цикл текста,
    Reset Params/Delete/Add Node/Apply/Refresh, Last result), Console
    (реальные события, Info/Warn/Error, Clear, прокрутка, cap 400), Content
    Browser (builtins: CheckerTexture/NoiseTexture/Cube/Sphere/Quad/
    DefaultMaterial/ExampleGraph/DefaultDockLayout + реальный скан
    `examples/3d`, Refresh, честные метаданные без выдуманного превью),
    Profiler (`FrameProfiler` summary + спарклайн без аллокаций в кадре).
  - Save/Load проекта (свой `json.rs`, schema 1: dock layout JSON + граф/
    параметры/позиции + viewport) в `%TEMP%/opencode/3tone_editor_project.json`,
    Ctrl+S/L/N, ошибки — в Console; round-trip побайтово; New/Reset.
  - Встроенный 5x7 fallback-шрифт + кэш shaping'а `ui_text` с LRU/atlas.
- Тесты: 29 в `cargo test --example editor` (модель/граф/параметры/
  инспектор/консоль/контент/профайлер/UI-ввод/мышь/док/save-load/ошибки/
  рендер без GL), 3 новых в `ui_node_editor`, всего lib 860 (на момент
  приёмки; `cargo test --lib ui_node_editor::` 24, `ui_dock_ui::` 15).
- Живая проверка владельцем: `cargo build --example editor` +
  запуск `THREETONE_EDITOR_MAX_FRAMES=100000` — окно «3Tone Editor —
  EDITOR-001» открылось и работает (скриншот: 3D-viewport с шахматным полом/
  кубом, Node Graph с узлами/связями/minimap, Content Browser, Console,
  Profiler, статус FPS 44.3/24.34 ms); штатный выход/закрытие процесса.
- Замечание по clippy: на момент приёмки `cargo clippy --example editor`
  блокировался чужими незакоммиченными правками `fbx.rs` (T-062d partial:
  `derivable_impls`/`unused_imports`); в temp-копии с патчем только этих
  fbx-линтов clippy примера/tests — 0; после завершения T-062d проверить
  repo-wide clippy в полных гейтах.
- Риски/замечания: `ppp=1.0` (Window не отдаёт DPI-масштаб; вёрстка
  логическая); аудио-статистика в Profiler не подключена; Viewport рисуется
  под прозрачные dock-leaf'ы (перекрытие плавающими панелями работает, т.к.
  контент остальных панелей непрозрачен); файловые ассеты `examples/3d`
  показываются метаданными без превью (честно); crate-level allow в
  `examples/editor/main.rs` (cast_*/too_many_lines/too_many_arguments/
  struct_excessive_bools) зеркалит `rust/src/lib.rs`, в библиотечных
  изменениях новых allow нет.
Основание: требование владельца («всё ещё не видел GUI универсального
редактора с инструментарием разработчика»), `gres/3tone/docs/Constant.txt`
(редактор графа/инспектор/консоль/профайлер/контент-браузер/запечка),
`docs/UI_RESEARCH.md`, ADR-012, готовый UI-стек (`ui_core`, `ui_immediate`,
`ui_text`, `ui_dock`, `ui_dock_ui`, `ui_node_editor`, `ui_render`,
`Renderer::submit_ui`), `render.rs`/`native.rs`, `json.rs`, `profile.rs`,
`graph/runtime/factory` (`lib.rs`/`runtime.rs`/`nodes.rs`). Зависит от
существующего UI/движка (в main). Не MVP: полноценное приложение-инструмент.

## Цель
Новый запускаемый GUI-пример **`3tone/examples/editor.rs`** (или
`examples/editor/main.rs` + подмодули в `examples/editor/`): нативное окно
3Tone с универсальным редактором и реальным инструментарием разработчика,
построенное на собственном UI-стеке и движке, запускаемое
`cargo run --example editor`. Не заглушка/скриншот: интерактивный редактор
с 3D-вьюпортом, графом узлов, инспектором, консолью, контент-браузером,
профайлером, меню/статус-баром, сохранением/загрузкой проекта (JSON) и
headless-тестами. Внешний вид — тёмная тема, аккуратная вёрстка через
`ui_dock`/`ui_dock_ui` (панели можно перемещать/ресайзить/закрывать/
открывать), текст через `ui_text::draw_text`/`UiDrawList` (шрифт — встроенный/
системный TTF, найти доступный шрифт или сгенерировать простой bitmap-шрифт
собственными средствами; без сторонних крейтов; на Windows взять
`C:\Windows\Fonts\segoeui.ttf`/`consola.ttf`, при отсутствии — fallback
простой встроенный пиксельный шрифт/подпись, не паниковать).

## Объём (файлы: `3tone/examples/editor.rs` или `examples/editor/main.rs` +
`examples/editor/*.rs`; минимальные правки `3tone/rust/src/*` допускаются
ТОЛЬКО если без них реально нельзя — например, отсутствующий виджет
`label`/`text_input`/`panel` в `ui_immediate.rs`; в отчёте обосновать;
НЕ трогать `shader.rs`/`platform_gl.rs`/`fbx.rs`/`iso_world.rs`/`particles.rs`
— другие задачи)
1. **Каркас приложения:**
   - Нативный цикл (по образцу `examples/arena_demo.rs`/`native.rs`:
     `platform::platform().create_render_target("3Tone Editor", 1280, 800)`,
     `NativeHost` или собственный цикл с `poll_events`/`begin_frame`/
     `submit_ui`/`swap_buffers`, корректный выход по Esc/закрытию окна/
     кнопке Quit; без `std::process::exit` там, где можно штатно выйти);
     - обработка ввода: мышь (позиция/кнопки/колесо), клавиатура (WASD/стрелки,
       Space, Delete, Esc, F5, Ctrl+S/L, Tab/1..7) из `InputEvent`
       (`Enter`/`Leave`/`Key`/`MouseMove`/`MouseButton`/`MouseWheel`/
       `Character`/`Resize` — изучить `input.rs`/окно); DPI/масштаб;
   - тёмная тема `UiTheme`/`DockStyle`, верхнее меню/тулбар (кнопки:
     New/Open/Save, Validate, Run/Stop, Pause/Step, Theme, Quit) и статус-бар
     (FPS, frame ms, выбранный узел, zoom, статус сохранения); подсказки
     управления;
   - **Dock-панели** (`ui_dock::DockLayout` + `ui_dock_ui::DockUiState`):
     Viewport, Node Graph, Inspector, Console, Content, Profiler — стартовая
     раскладка (слева/центр/справа/снизу), перетаскивание/ресайз/табы/
     закрытие/открытие через меню; `build_draw_list` + собственные панели
     рендерятся в `UiDrawList`; клики по табам/сплиттерам/докам работают
     через `DockUiState::{pointer_down,pointer_move,pointer_up}`;
     `DockLayout::to_json_str/from_json_str` для сохранения раскладки.
2. **3D Viewport (реальный рендер):** панель Viewport рисует настоящую 3D-сцену
   через `Renderer`: загрузка/upload `MeshAsset` (например, цветной/текстурный
   куб/плоскость/сфера/GA-меш), `Material` (albedo/текстура — сгенерировать
   `TextureAsset`/CheckerTexture собственным кодом), камера (`render::Camera`
   /GA-поза), освещение (существующий lit-путь; если T-064 ещё не влит —
   directional/ambient), `DrawCommand` (`SetViewport` в область Viewport,
   `SetCamera`, `Clear`/depth, `DrawIndexed`, при наличии — `DrawSkinned`/
   `DrawParticles` не обязательно). Управление камерой в Viewport: орбита
   (drag ЛКМ/ПКМ), zoom колесом, pan; сетка/оси можно линиями через UI или
   геометрией; в Viewport показывать выбранный/редактируемый объект и
   реакцию на параметры инспектора (например, цвет/скорость вращения/
   размер/видимость) в реальном времени. Закадровый/GL-путь: если GL-контекст
   недоступен — понятное сообщение в консоль/UI (не паника); UI-рендер
   `submit_ui` поверх 3D; корректный viewport/scissor (не ломать UI).
3. **Node Graph (реальный редактор графа):**
   - Использовать `ui_node_editor::{NodeEditor, EditorCamera, NodeSpec,
     PortSpec, PortRef, EditorNodeId, LinkId, PortDirection}` (изучить API:
     add_node/set_node_position/connect/disconnect/hit_node/hit_port/hit_link/
     begin_node_drag/update_node_drag/end_node_drag/begin_marquee/
     update_marquee/end_marquee/begin_link_drag/update_link_drag/end_link_drag/
     select_*/toggle_*/clear_selection/minimap/camera_mut/transform/
     world_to_screen/screen_to_world) + собственный рендер узлов/портов/
     связей/сетки/рамки выделения/minimap в `UiDrawList` (rect/rect_outline/
     quad/линии/текст) — в `ui_node_editor.rs` нет готового draw-list билдера,
     поэтому нарисовать по его геометрии (`node_screen_rect`, `port_screen_
     position`, `nodes()`, `links()`) или добавить небольшой
     `pub fn build_draw_list(&self, viewport: Rect) -> Result<UiDrawList,
     EditorError>` в `ui_node_editor.rs` (минимальная правка lib допустима,
     с тестами; это предпочтительно для переиспользования);
   - Граф — реальные узлы 3Tone-графа (не декоративные): минимум 5–7 узлов
     с типизированными портами (например, `Number`/`Constant` → `Math`/
     `Blend` → `Color`/`Texture` → `Output`/`Scene`, или `CheckerTexture`/
     `NoiseTexture` → `Image/Blend` → `Material` → `RenderScene`; типы портов
     `f32`/`Texture`/`Material`/`Scene` и т.п.), 4+ связи; синхронизация с
     ядром: при Validate/Run собирать/проверять `Graph`/`Value` через
     `Graph`/`runtime::Executor`/`Factory` (изучить `lib.rs`/`runtime.rs`/
     `nodes.rs`/`factory.rs`; использовать реальные узлы/кернелы, если
     возможно) — результат/ошибки в Console/Inspector; редактирование
     параметров узла (числа/строки/цвет/вкл) из Inspector меняет граф и
     результат/Viewport; 
   - Взаимодействия: pan (drag пустого места/средняя кнопка), zoom колесом,
     выбор узла/связи кликом (selection), drag узла, marquee выделение,
     drag от порта к порту с созданием связи при совместимых типах/ошибкой
     в Console при несовместимости, удаление узла/связи (Delete), добавление
     узла из палитры (кнопки/цикл типов), авто-раскладка/Reset, minimap;
     всё детерминированно/без паник.
4. **Inspector:** свойства выбранного узла (id, title, тип, порты, позиция,
   связи), редактирование параметров (slider/checkbox/кнопки/текст-поле если
   есть; иначе +/- кнопки/циклы значений), отображение результата
   Validate/Run, кнопки Add Node/Delete/Reset; при выборе связи — её
   from/to/тип. Параметры реально влияют на граф/Viewport.
5. **Console:** журнал событий (уровни Info/Warn/Error, frame/time, текст) с
   прокруткой и кнопкой Clear; реальные записи: старт приложения, загрузка
   шрифта/темы, Validate/Run результаты/ошибки, добавление/удаление узлов,
   создание/удаление связей (включая отказы типов), Save/Load, переключение
   темы, выбор; ограничение истории (ring/vec cap), автоскролл.
6. **Content Browser:** список реальных ассетов/ресурсов редактора:
   встроенные/процедурные (CheckerTexture, NoiseTexture, Cube/Quad mesh,
   Material, ExampleGraph, Dock layout) + сканирование реальной папки
   (например, `3tone/examples/3d` или `assets/` если есть; относительные
   пути, без падений на отсутствии/не-UTF8; кнопка Refresh); выбор элемента
   показывает метаданные/превью (имя, тип, размер/разрешение) в
   Inspector/Console; действие «Load/Preview» для текстуры/меша (если
   доступно; иначе пометка типа/пути — но не выдуманные файлы); без
   сторонних зависимостей.
7. **Profiler:** реальный `FrameProfiler` (record фаз/кадра, latest/summary:
   FPS, avg/min/max ms, frame count), обновление каждый кадр; опционально
   аудио-статистика, если аудио есть; график/полоска последних N кадров
   (спарклайн из прямоугольников в UiDrawList) — без аллокаций в кадре
   (preallocated ring).
8. **Сохранение/загрузка проекта:** кнопки Save/Load (и Ctrl+S/Ctrl+L):
   сериализация состояния редактора (dock layout JSON через `ui_dock`,
   граф: узлы/позиции/параметры/связи через собственный `json.rs` или
   существующий формат Graph JSON; тема/настройки) в файл вне репозитория
   (например, `%TEMP%/opencode/3tone_editor_project.json` или
   `std::env::temp_dir().join("3tone_editor_project.json")`; путь показать
   в Console/статусе) и загрузка с валидацией/ошибками в Console (не
   паника); кнопка New сбрасывает sample-проект; round-trip тест.
9. **Тесты (`#[cfg(test)]` в example/modules; компилируются `cargo test
   --all-targets`/`cargo test --example editor`, не требуют окна/GPU):**
   - редакторная модель: создание sample-графа (>=5 узлов/связей),
     add/remove node, connect/disconnect с проверкой типов/запретом циклов
     (если применимо), выбор/drag/marquee/link-drag (через `ui_node_editor`),
     inspector-редактирование параметров, validate/run через ядро
     (успех/ошибка), console log/cap/clear, content list/refresh/selection,
     profiler summary, Save/Load JSON round-trip (граф+dock layout),
     New/Reset, обработка ввода (клавиши/мышь) без паник; >=10 тестов;
   - оформление: `#![warn(clippy::all, clippy::pedantic)]`, doc-комментарии
     на английском, без `unsafe`/новых зависимостей/`unwrap()`/`expect()`/
     `panic!`/`TODO` в неттестовом коде (в тестах `unwrap` можно), MSRV 1.70;
     `rustfmt --edition 2021 examples/editor.rs` (или файлы);
     `cargo check --example editor`, `cargo clippy --example editor -- -D
     warnings` (0, включая `--tests`), `cargo test --example editor` (>=10
     passed), `cargo test --lib` (857+ зелёные, существующее не ломать),
     `cargo run --example editor` — попытаться локально запустить (окно/GPU
     есть на машине владельца; если сможешь — сними/проверь, что окно
     открылось и процесс живёт/закрывается штатно; не блокируйся при
     ограничениях среды, сообщи фактический результат). Полные гейты не
     запускай; commit не делай; отчёт по Agents.md с временем, панелями/
     управлением/тестами/скриншотами-фактами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe`/новые
  зависимости; статичный скриншот/картинка вместо интерактивного UI;
  «панели» без реального содержимого/без ввода; граф из 2 декоративных
  квадратиков без типов/связей/редактирования/исполнения; отсутствие
  dock-перетаскивания/ресайза/табов; Viewport без реального 3D-рендера
  (или ломает UI/scissor/viewport); консоль/инспектор/профайлер/контент-
  браузер — фиктивные тексты/не реагируют; нет Save/Load/round-trip;
  паника/зависание на отсутствии шрифта/GL/файла; ломка существующих
  тестов/примеров; тесты только «для галочки».

## Не-цели
- Полный редактор всех узлов движка/полный Undo-Redo/копипаст/мультивыбор
  связей/локализация/плагины/сцена как в AAA (базовый robust-функционал
  достаточен, расширения — отдельные задачи); новые графические бэкенды;
  интеграция с T-064/T-063b (если их API уже в main — можно показать, но
  не блокироваться); изменение `shader.rs`/`platform_gl.rs`/`fbx.rs`/
  `iso_world.rs`/`particles.rs`; T-066/DEMO-003.
