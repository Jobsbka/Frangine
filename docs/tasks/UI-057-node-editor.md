# UI-057 — `ui_node_editor`: pan/zoom канвас, ноды/порты/связи, hit-test, drag/marquee, minimap

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 01:40 GMT+3. Возвращено: 2026-12-30 01:44 GMT+3.
Длительность (факт): ~4 мин.

## Результат приёмки
- `ui_node_editor.rs`: `EditorNodeId(u64)`, `LinkId`, `PortDirection{Input,
  Output}`, `PortRef`, `PortSpec`, `NodeSpec`, `EditorNode`, `EditorLink`,
  `MinimapNode`; лимиты MAX_NODES=1024/MAX_LINKS=4096/MAX_PORTS_PER_NODE=64
  (суммарно входы+выходы)/MAX_STRING_LEN=256.
- `NodeEditor`: add_node (валидация/детерминированные id с 1), remove_node
  (чистит связи/выделение/drag; unknown -> ошибка), node/link/nodes/links/
  ports_of/set_node_position; connect (направления/существование/self/
  дубликат пары/равенство data_type/цикл через has_path/лимит, без мутаций
  при ошибке), disconnect, has_path.
- `EditorCamera`: pan/zoom (0.1..=8.0, zoom_by clamp, set_pan/set_zoom,
  pan_by screen-space), `transform()`/`world_to_screen`/`screen_to_world`
  через `ui_ga::GaUiTransform` (translation=pan, scale=[zoom,zoom]).
- Hit-test: `hit_node` (обратный порядок id = topmost, включительно),
  `port_world_position/port_screen_position/port_screen_rect`
  (`y = pos.y + size.y*(i+1)/(n+1)`, входы слева/выходы справа),
  `hit_port` (topmost-узел/ближайший порт в радиусе), `hit_link`
  (кубическая Безье в screen-space, offset max(40,|dx|*0.5), 32 сегмента,
  inclusive tolerance, ближайшая связь/меньший LinkId, без аллокаций).
- Взаимодействия: selected_nodes/selected_links, select_only_*/toggle_*/
  clear_selection; node drag (capture offset, атомарные ошибки); marquee
  (экранные endpoint'ы, world-пересечение включительно, вырожденная рамка
  ничего не выделяет, end возвращает отсортированный Vec); link drag
  (старт только с Output, preview/cancel, end: None -> Ok(None), валидный
  Input -> connect, ошибки без изменения графа; drag сбрасывается);
  minimap (padding 2% меньшей стороны, uniform scale/центрирование,
  clamp внутрь mapping, независимость от камеры, пусто -> пусто, mapping
  валидируется).
- `EditorError`: все варианты + UnknownLink/EmptyString/Ga(UiGaError),
  Display/Error/source, From<UiGaError>.
- 21 тест `ui_node_editor::` (add/remove/cleanup/лимиты, connect ошибки без
  мутаций/циклы/has_path, camera round-trip/zoom/pan/hit, hit_link,
  drag node/marquee/link drag, minimap, Display/Error, детерминизм,
  тест-страж отсутствия запрещённых паттернов); `cargo test --lib` — 562
  passed; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
- Принятые соглашения/риски: MAX_PORTS_PER_NODE суммарный; remove_node
  отсутствующего id -> UnknownNode; end_link_drag на невалидную цель
  возвращает типизированную ошибку при сброшенном drag и неизменном графе;
  minimap валидирует mapping даже для пустого редактора; JSON/отрисовка/
  синхронизация с core Graph — не-цели (отдельные задачи).
Основание: `docs/UI_RESEARCH.md` (node graph editor), ADR-012 (отдельная
graph model/view, camera pan/zoom, spatial hit-test, minimap; внутри UI —
GA-геометрия), `docs/tasks/UI-051-057-plan.md` (UI-057), `ui_ga.rs`
(`GaUiTransform`/`GaUiPoint` для pan/zoom), `ui_core.rs` (Rect/Vec2/UiError).
Зависит от UI-050/UI-053 (T-053/ui_ga) — в main.

## Цель
Новый zero-dependency модуль `3tone/rust/src/ui_node_editor.rs`: **модель
и view** редактора графа (headless, без GL): канвас с pan/zoom (через
`GaUiTransform` из `ui_ga`), ноды с портами входа/выхода и типами,
связи output→input с проверками (порты/типы/дубликаты/self/циклы),
hit-test нод/портов/связей в экранных координатах, перетаскивание нод,
рамка выделения (marquee), drag-link (создание связи перетаскиванием),
выделение и minimap. Синхронизация с core `Graph`/инспектором — через
простые данные (title/data_type); без окна/потоков/времени.

## Объём (новый файл `3tone/rust/src/ui_node_editor.rs` + одна строка
`pub mod ui_node_editor;` в `lib.rs`; другие файлы не трогать)
1. **Типы/лимиты**:
   - `EditorNodeId(u64)` (Copy/Eq/Ord/Hash, `get`, `Display`);
     `PortDirection { Input, Output }`; `PortRef { node: EditorNodeId,
     port: u32, direction: PortDirection }` (Copy/Eq/Ord/Hash);
     `LinkId(u64)`.
   - `PortSpec { name: String, data_type: String }` (лимиты длины/непустые;
     валидация finite/лимиты), `NodeSpec { title: String, position:
     [f32;2], size: [f32;2], inputs: Vec<PortSpec>, outputs: Vec<PortSpec> }`
     (position/size finite, size >0, разумные лимиты портов, напр.
     `MAX_PORTS_PER_NODE=64`, `MAX_NODES=1024`, `MAX_LINKS=4096`, длины
     строк <=256, checked).
   - `EditorNode` (id, title, position (world, top-left/центр — задокументируй;
     предпочтительно top-left), size (world), inputs/outputs), геттеры.
   - `EditorLink` (id, from: PortRef (Output), to: PortRef (Input)).
   - `NodeEditor`: `new()`, `add_node(spec) -> Result<EditorNodeId>`
     (детерминированный id счётчик), `remove_node(id)` (удаляет узел и все
     инцидентные связи, снимает выделение; идемпотентно/ошибка UnknownNode —
     выбери и задокументируй), `node(id) -> Result<&EditorNode, ...>`,
     `nodes()`, `links()`, `set_node_position(id, pos) -> Result`,
     `connect(from_output: PortRef, to_input: PortRef) -> Result<LinkId,
     EditorLinkError>`: проверить существование нод/портов/направлений,
     совместимость `data_type` (равенство строк), запрет self-связи
     (node from == node to), дубликата пары, **цикла** (DFS/BFS по
     направленным связям; при цикле ошибка без мутации), лимит связей;
     `disconnect(link_id) -> Result` (или bool), `has_path/cyclic` helper;
     `ports_of(id)`.
   - **Камера** `EditorCamera { pan: [f32;2], zoom: f32 }` (default pan 0,
     zoom 1; zoom clamp/validate `0.1..=8.0`; `set_pan/set_zoom/zoom_by`,
     `screen_to_world(point) -> Result<[f32;2], EditorError>`,
     `world_to_screen(point)` — через `GaUiTransform` из `ui_ga`:
     `translation=pan`, `scale=[zoom,zoom]`, `rotation=0`; проверить
     round-trip `screen_to_world(world_to_screen(p)) ≈ p`);
     `pan_by(delta_screen)` (сдвиг pan на delta, с учётом zoom? выбери:
     pan — в screen-space translation; задокументируй).
   - **Hit-test (screen coords, с учётом камеры)**:
     * `hit_node(screen_point) -> Option<EditorNodeId>`: topmost (порядок
       добавления/z: последний добавленный выше; или обратный порядок
       итерации) — точка в экранном rect ноды;
     * `port_screen_rect(node, port_ref, radius?)`/позиция порта на экране:
       входы слева, выходы справа (координаты в world: узел top-left +
       распределение портов по высоте; задокументируй формулу, например
       y = pos.y + (size.y * (i+1)/(n+1))), размер/радиус порта в world
       (например 6.0/zoom или фикс. world 8.0) — `hit_port(screen_point,
       radius_screen) -> Option<PortRef>` (topmost node, ближайший порт в
       радиусе; сначала выходы/входы в обратном порядке);
     * `hit_link(screen_point, tolerance_screen) -> Option<LinkId>`:
       связь как прямая (или квадратичная кривая Безье — если просто,
       лучше Безье; иначе отрезок) между центрами портов в world/экране;
       расстояние точки до сегмента/кривой <= tolerance; выбрать ближайшую
       связь/минимальный id при равенстве (детерминизм).
   - **Взаимодействие**:
     * выделение: `selected_nodes() -> &BTreeSet<EditorNodeId>`/
       `selected_links()`, `select_only_node(id)`, `clear_selection`,
       `toggle_node_selection` (опционально);
     * drag node: `begin_node_drag(node, pointer_world) -> Result<()>`;
       `update_node_drag(pointer_world) -> Result<()>` (сдвиг позиции с
       учётом offset захвата; clamp/лимиты опционально); `end_node_drag() ->
       Result<Option<EditorNodeId>>`; ошибки без NaN;
     * marquee: `begin_marquee(screen_point)`, `update_marquee(screen_point)`
       (прямоугольник в world или screen; нормализовать min/max; выделить
       узлы, чьи world-rect пересекаются с рамкой; `selected_nodes`),
       `end_marquee() -> Result<Vec<EditorNodeId>>`, `marquee_rect()` для
       отрисовки;
     * drag-link: `begin_link_drag(from_port, pointer_world)` (допустимы
       output→input и input→output с автоопределением направления? —
       задокументируй: например начинать можно только с output или с любого
       и нормализовать направление); `update_link_drag(pointer_world)`;
       `end_link_drag(target_port: Option<PortRef>) -> Result<Option<LinkId>,
       EditorLinkError>` (если target валиден и connect успешен — создаёт
       связь; иначе отменяет без изменений); `link_drag_preview() ->
       Option<(PortRef, [f32;2])>`; `cancel_link_drag()`;
     * **minimap**: `minimap(mapping: Rect) -> Result<Vec<MinimapNode>,
       EditorError>`: вычислить bounding box всех нод в world (пусто ->
       пустой Vec), вписать в `mapping` с сохранением аспекта/полями (padding
       2% или 4px — задокументируй), вернуть для каждой ноды `MinimapNode {
       node, rect: Rect (в screen coords mapping) }`; `screen_to_minimap`/
       клик по minimap → pan камеры? (опционально; если просто —
       `pan_to_minimap_point(mapping, point)` центрирует камеру на мировой
       точке; иначе не обещай).
   - `EditorError: Display + Error` (+ `From<UiGaError>`/при необходимости):
     `UnknownNode`, `UnknownPort`, `WrongDirection`, `TypeMismatch`,
     `DuplicateLink`, `SelfConnection`, `CycleDetected`, `TooManyNodes`,
     `TooManyLinks`, `TooManyPorts`, `InvalidSize`, `NonFinite`,
     `InvalidZoom`, `InvalidSelection`/`NoActiveDrag`, `NumericOverflow`,
     `StringTooLong`, `AllocationFailed` — без паник.
   - Лимиты/детерминизм: все коллекции BTreeMap/BTreeSet/Vec в порядке
     добавления; никаких RandomState/времени; никаких аллокаций в
     hit-test? (допустимы локальные Vec в minimap; hit-test — без
     аллокаций); проверки finite/overflow.
2. **Тесты** (`#[cfg(test)]`, headless, строгие):
   - add/remove node (удаление чистит связи/выделение), лимиты/ошибки
     (invalid size/NaN/string too long/too many ports/nodes/links) без
     мутаций;
   - connect: success создаёт связь с id; wrong dir/unknown node/port/
     type mismatch/duplicate/self/cycle (A→B, B→C, C→A -> CycleDetected без
     мутации); disconnect; has_path;
   - camera: default; zoom clamp/errors; pan; world_to_screen/
     screen_to_world round-trip (с pan/zoom); hit_node/hit_port с камерой
     (пан/зум меняют экранные координаты согласно формуле);
   - hit_link: точка на/около отрезка/кривой -> LinkId; далеко -> None;
     несколько связей -> ближайшая/детерминизм;
   - drag node: begin/update/end двигает позицию на delta (с учётом
     capture offset), ошибки вне drag/NaN без мутации;
   - marquee: рамка выделяет пересекающиеся ноды (не касание? — политика
     включительно/исключительно задокументируй), пустая рамка снимает
     выделение, end возвращает список, координаты с учётом камеры;
   - link drag: output→input создаёт связь; несовместимый тип/неверный
     порт/отпускание в пустоту -> отмена без изменений; preview;
   - minimap: пустой редактор -> пусто; 2-3 ноды вписываются в mapping
     rect с сохранением пропорций/внутри rect; детерминизм; камера не
     влияет на minimap;
   - `EditorError: Display + Error`; детерминизм; отсутствие panic/unwrap/
     unsafe/allow в библиотечном коде; `cargo test --lib` зелёные; `cargo
     clippy --lib --tests -- -D warnings` — 0 ошибок.
3. **Оформление**: doc-комментарии на английском; контракт координат
   (world: top-left ноды, экран: camera `GaUiTransform` translation=pan,
   scale=zoom; y вниз), формула портов/связей/hit-test/minimap, порядок
   topmost, политика выделения — в module docs. Файлы только
   `ui_node_editor.rs` + строка в `lib.rs`; не трогай docs/CHANGELOG/README/
   другие модули; MSRV 1.70. Локально: rustfmt, `cargo test --lib
   ui_node_editor::`, `cargo test --lib`, `cargo check`, `cargo clippy --lib
   --tests -- -D warnings`. Полные гейты не запускай. Отчёт по Agents.md с
   временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне
  `ui_node_editor.rs`/`lib.rs`.
- Нет проверок портов/типов/циклов, hit-test без камеры/зума, drag/marquee/
  link-drag/minimap-заглушки, паника/NaN на неизвестных id/пустом
  редакторе/нулевом zoom, недетерминированный порядок, обход `ui_ga` при
  pan/zoom (если не через GaUiTransform — обоснуй/исправь).
- Тесты только на happy path; нет проверок ошибок/границ/камеры/выделения/
  детерминизма.

## Не-цели
- Отрисовка UI-батчей/текста редактора (через `ui_render`/`submit_ui`
  позже), синхронизация с core `Graph`/инспектором (отдельный адаптер),
  undo/redo, JSON-персистентность, автоматическая раскладка (layout
  algorithm); UI-053b docking.
