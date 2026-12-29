# UI-053 — `ui_dock`: split-дерево доков, вкладки, плавающие панели, JSON

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 01:09 GMT+3. Возвращено: 2026-12-30 01:13 GMT+3.
Длительность (факт): 4 мин.

## Результат приёмки
- `ui_dock.rs`: `PanelId` (new/named через FNV-1a 64/Display), `SplitDir`,
  `FloatingPanel`, `DockLeaf`/`DockPlacement`/`DockLayout` с приватным
  бинарным деревом `Leaf{tabs,active} | Split{dir,ratio,first,second}`;
  лимиты MAX_PANELS=256/MAX_DEPTH=32/MAX_TABS_PER_LEAF=64, ratio 0.1..=0.9
  (clamp в split-операциях, строгая проверка в JSON), min leaf 8.0.
- Операции: open_panel (дубль -> фокус), close_panel (collapse/empty,
  правило active), focus_panel/activate_tab/active_panel, split_focused/
  split_leaf, move_tab/dock_panel, float_panel/dock_floating, layout
  (depth-first first->second, ratio-деление, дети >= min; floating отдельно),
  panels/leaves/floating/panel_count/is_empty/is_open/validate; ошибки
  `DockError: Display + Error + source(JsonError)` без частичных мутаций.
- JSON schema 1: `{schema:1, root: node|null, floating:[{panel, rect:{min,max}}]}`;
  leaf/split узлы; строгий разбор (ключи/типы/версия/дубли/пустые листья/
  active/ratio/rect/лимиты/глубина); round-trip сохраняет дерево/вкладки/
  active/floating/ratio. Соглашение для PanelId: значения <= 2^53-1 пишутся
  числом, большие (обычно FNV-хеши) — канонической десятичной строкой ради
  точного round-trip при f64-ядре json.rs; парсер принимает обе формы.
- 27 тестов `ui_dock::` (PanelId/FNV, open/close/collapse/empty/active,
  split/layout точные/вложенные/min-size, move/float/dock, ошибки без
  мутации, лимиты/глубина, JSON round-trip/отказы, Display/Error/source,
  детерминизм); `cargo test --lib` — 468 passed; `cargo clippy --lib --tests
  -- -D warnings` — 0 ошибок; в библиотечной части нет allow/unwrap/panic/
  unsafe/TODO.
- Принятые ограничения/дальше: ratio не меняется после создания (resize-
  сплиттеры/leaf-keyed drag — UI-053b вместе с отрисовкой); focus не
  сериализуется (восстанавливается на active первого листа/первого
  floating); строковое кодирование крупных PanelId — осознанное решение
  (при строгом числовом u64 потребуется расширение json.rs).
Основание: `docs/UI_RESEARCH.md`, ADR-012 (dock = binary split tree + tabs +
отдельный floating list, generational/устойчивые PanelId, инварианты,
транзакции, логические имена панелей), `docs/tasks/UI-051-057-plan.md`
(UI-053). Зависит от UI-050 (`ui_core.rs`: Rect/UiError/json через
`crate::json`).

## Цель
Новый zero-dependency модуль `3tone/rust/src/ui_dock.rs`: **модель** docking
для редактора (не рендер): бинарное split-дерево листьев с вкладками,
стабильные логические `PanelId`, отдельный список плавающих панелей,
операции open/close/focus/activate-tab/split/move-tab/float/dock,
детерминированный расчёт геометрии (Rect в логических пикселях) и строгая
JSON-персистентность (schema 1) через `crate::json`. UI-отрисовка/перетаскивание
мышью подключаются позже (UI-053b) поверх `ui_core`/`ui_immediate`.

## Объём (новый файл `3tone/rust/src/ui_dock.rs` + одна строка
`pub mod ui_dock;` в `lib.rs`; другие файлы не трогать)
1. **Типы**:
   - `PanelId(u64)` (Copy/Eq/Hash/Ord): `new(u64)`, `named(&str)` —
     детерминированный FNV-1a 64 хеш UTF-8 имени (без RandomState/времени);
     `get()`, `Display`; логические имена устойчивы между сессиями.
   - `SplitDir { Horizontal, Vertical }` (Horizontal = дети слева/справа
     по X, Vertical = сверху/снизу по Y — задокументируй).
   - `FloatingPanel { panel: PanelId, rect: Rect }` (валидировать rect:
     finite, положительные размеры; clamp/проверка при layout).
   - `DockLayout` (или `DockState`) — владелец дерева/плавающих:
     * корень: либо пусто (`None`/`Empty`), либо `Leaf { tabs: Vec<PanelId>,
       active: usize }`, либо `Split { dir, ratio: f32, first: Box<Node>,
       second: Box<Node> }` (Node приватный; ratio ограничен `0.1..=0.9`,
       clamp или ошибка — выбери и задокументируй; предпочтительно clamp
       при resize/операциях + валидация диапазона в JSON);
     * лимиты: `MAX_PANELS = 256`, `MAX_DEPTH = 32`, `MAX_TABS_PER_LEAF =
       64` (или разумные; checked); ошибки `DockError: Display + Error`
       (`UnknownPanel`, `PanelAlreadyOpen`, `NotFloating`, `InvalidRect`,
       `InvalidRatio`, `DepthExceeded`, `TooManyPanels`, `EmptySplit`/
       `InvalidGeometry`, `Json(JsonError)`/`InvalidJson`, `UnsupportedSchema`,
       `EmptyLeaf` и т.п.); без паник/unwrap.
     * API (имена уточни, но контракт сохрани):
       - `new()/default()` — пустой док; `is_empty()`, `panel_count()`,
         `panels()`/`leaves()`/`floating()`;
       - `open_panel(panel)` (если уже открыта в дереве/плавает — фокус на
         неё, без дубля; иначе добавить вкладкой в активный/последний лист
         или создать корневой лист; лимит -> ошибка без мутации);
       - `close_panel(panel) -> Result<(), DockError>` (убрать из листа/
         плавающих; пустой лист удалить, split с одним ребёнком схлопнуть в
         оставшегося; если дерево опустело — пустое состояние; ошибка
         `UnknownPanel` без мутации);
       - `focus_panel(panel)`, `activate_tab(leaf?, panel)` / `active_panel()`
         (активная вкладка в листе; глобальный focus id опционален);
       - `split_focused(dir, ratio, new_panel) -> Result<(), DockError>` или
         `split_leaf(panel_in_leaf, dir, ratio, new_panel)`: делит лист на
         две части с новой вкладкой в новой части; ratio clamp/проверка;
         лимиты; ошибки без частичных мутаций;
       - `move_tab(panel, target_panel, target_leaf/index?) ->
         Result<(), DockError>` / `dock_panel(panel, target_panel)`:
         перенос вкладки в другой лист/цель (вкладка добавляется, лист-
         источник схлопывается при опустошении; дубликаты запрещены);
       - `float_panel(panel, rect) -> Result<(), DockError>` (убрать из
         дерева/вкладок, добавить в floating; при необходимости схлопнуть
         лист), `dock_floating(panel, target_panel) -> Result<(), DockError>`
         (вернуть в лист target_panel как вкладку);
       - `set_splitter_ratio(panel_in_split?, ratio)` или
         `resize_split(dir/leaf, delta)` — если просто; иначе задокументируй
         неизменяемость ratio в этой версии (только через JSON/split);
       - `layout(viewport: Rect) -> Result<Vec<DockPlacement>, DockError>`
         (или `DockView`): детерминированный обход дерева (сначала first,
         затем second; leaf -> активная панель), возвращает для каждого
         листа `DockPlacement { leaf_tabs? / panel: PanelId, rect: Rect,
         tabs: Vec<PanelId>, active: usize }` (можно `leaf_rect` + tabs);
         содержимое split делится по ratio (`first = size*ratio`,
         `second = остаток`), пустые/нулевые rect -> геометрия с min-size
         или ошибка; floating-панели в layout не входят (отдельный
         `floating()`); проверить: rect'ы листьев не перекрываются и лежат
         в пределах viewport (с точностью f32), при viewport меньше
         min-size — clamp/ошибка по политике; задокументируй.
   - **JSON** `DockLayout::to_json`/`from_json`/`to_json_str`/`from_json_str`
     через `crate::json` (строгий, schema 1):
     `{"schema":1,"root": <node|null>, "floating":[{"panel":<u64>,"rect":{...}}]}`;
     node: `{"kind":"leaf","tabs":[u64...],"active":n}` или
     `{"kind":"split","dir":"horizontal"|"vertical","ratio":0.x,"first":node,
     "second":node}`; строгая проверка: неизвестные ключи/типы/версия ->
     `JsonError`/`UnsupportedSchema`/`InvalidJson`; дубликаты panel между
     листьями/плавающими; пустые листья; active вне диапазона; ratio вне
     диапазона; превышение лимитов/глубины; ошибка не оставляет частичного
     состояния (сначала парсинг/валидация во временную структуру, потом
     возврат). Round-trip сохраняет дерево/вкладки/активные/floating/ratio.
2. **Тесты** (`#[cfg(test)]`, строгие, без внешних ресурсов):
   - PanelId::named детерминирован и различает имена; open/focus/дубликаты;
     close/collapse/empty; добавление вкладок в один лист, активация вкладок,
     active после close (выбор соседней вкладки — правило задокументируй);
     split focused (Horizontal/Vertical), ratio clamp/валидация, layout
     координат (viewport 1000x800, ratio 0.5/0.3 -> точные rect'ы, порядок
     first/second, без перекрытий/в пределах viewport), вложенные split
     (2-3 уровня), min-size/маленький viewport по политике; move_tab/
     dock_panel/float_panel/dock_floating — инварианты (нет дублей, нет
     пустых листьев, source схлопывается, floating отдельно); ошибки
     UnknownPanel/лимиты/DepthExceeded/InvalidRect без мутации;
     JSON round-trip (включая floating/ratio/активные вкладки), отказы
     (schema=2, неизвестный kind/ключ, дубликат панели, пустой tabs,
     active вне диапазона, ratio 0/1/NaN, битые rect, глубина/лимиты);
     `DockError: Display + Error + source` (для JsonError), детерминизм
     layout/JSON; отсутствие panic/unwrap/unsafe/allow в библиотечном коде;
     `cargo test --lib` зелёные; `cargo clippy --lib --tests -- -D warnings`
     — 0 ошибок.
3. **Оформление**: doc-комментарии на английском; инварианты дерева,
   политики ratio/min-size/clamp, порядок обхода, JSON-схема — в module
   docs. Файлы только `ui_dock.rs` + строка в `lib.rs`; не трогай docs/
   CHANGELOG/README/другие модули. MSRV 1.70. Локально: rustfmt,
   `cargo test --lib ui_dock::`, `cargo test --lib`, `cargo check`,
   `cargo clippy --lib --tests -- -D warnings`. Полные гейты не запускай.
   Отчёт по Agents.md с временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `ui_dock.rs`/
  `lib.rs`.
- Плоский список панелей вместо split-дерева/вкладок, отсутствие
  инвариантов (пустые листья/дубли/висячие active), layout с перекрытиями
  или выходом за viewport, нестрогий JSON/частичные мутации при ошибках,
  паника на пустом дереве/неизвестной панели/NaN ratio.
- Тесты только на happy path; нет тестов на collapse/дубли/JSON-отказы/
  layout/ошибки/детерминизм.

## Не-цели
- Отрисовка доков/табов/сплиттеров и drag-to-dock мышью (UI-053b поверх
  `ui_core`/`ui_immediate`); панели-контент/инспектор; персистентность на
  диск (только строки JSON); интеграция в DEMO-002 (меню не требует dock).
