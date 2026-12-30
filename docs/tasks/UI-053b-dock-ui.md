# UI-053b — Dock UI: отрисовка split-дерева/табов/сплиттеров, drag/resize/float

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 13:01 GMT+3. Возвращено: 2026-12-30 13:07 GMT+3.
Длительность (факт): 6 мин.

## Результат приёмки
- `ui_dock.rs` (JSON-схема не изменена): `DockSplitter`, `SPLITTER_THICKNESS=6.0`,
  `DockError::UnknownSplit(Vec<bool>)`; `splitter_handles(viewport)` (pre-order
  обход, полоса 6px по центру границы на всю перпендикулярную ось),
  `split_rect_for_path`, `set_split_ratio(path, ratio)` (finite clamp
  MIN..=MAX, NaN -> InvalidRatio, неизвестный путь/лист -> UnknownSplit без
  мутации), `leaf_at(viewport, point)` (включительные границы, первый лист
  при равенстве, floating исключён), `set_floating_rect` (только floating,
  валидация rect, без мутации при ошибке); +5 тестов (32 всего `ui_dock::`).
- `ui_dock_ui.rs`: `DockUiError` (Display+Error+source+From<DockError/UiError>),
  `DockUiConfig` (tab height/width/close, drag threshold), `DockStyle`,
  `DockUiEvent`, `DockDragPreview`, `DockTabRect`, `DockFloatingRect`,
  `DockUiState`/`DockView` (владение DockLayout + drag state; `new`,
  `with_config`/`with_config_and_style` с валидацией, `layout/into_layout`,
  `is_dragging/drag_preview/cancel_drag`).
- `build_draw_list(viewport, ppp) -> UiDrawList`: фоны листьев, tab bar,
  вкладки (активная акцентом), close-кнопка, сплиттеры, floating (фон/title
  bar/рамка), preview/drop-target подсветка; все примитивы `UiShader::Rect`
  atlas 0, физические px через ppp, clip viewport/leaf/floating; текст не
  растеризуется, геометрия экспонируется (`tab_rects`, `splitter_rects`,
  `floating_rects`); `list.validate()` в тестах.
- Интеракции: hit-test topmost floating (обратный порядок) > splitter >
  close > tab > лист; splitter resize вживую меняет ratio (cancel
  восстанавливает); клик вкладки активирует; close закрывает/схлопывает;
  drag вкладки в другой лист -> move_tab, вне viewport -> float_panel
  (320×240, grab offset), на тот же лист/поверх floating -> отмена; drag
  floating title-bar двигает rect (заголовок clamp в viewport); drop
  floating на docked-лист -> dock_floating (порог 4px — клик без движения не
  докает); ошибки/NaN без паник/частичных изменений.
- 15 тестов `ui_dock_ui::` (resize/activate/close/collapse/move tab/float/
  dock/float drag/ошибки без мутации/JSON-неизменность, draw list
  validate/ppp/порядок/цвета, headless `ui_render::render_to_texture`
  детерминизм/пиксели); `cargo test --lib` — 582 passed; `cargo clippy --lib
  --tests -- -D warnings` — 0 ошибок; в библиотечной части нет allow/unwrap/
  expect/panic/unsafe/TODO.
- Принятые соглашения/риски: `DockError` получил новый вариант
  `UnknownSplit` (внешний exhaustive-match обновить при необходимости);
  добавлен минимальный `DockLayout::set_floating_rect`; drop вкладки поверх
  floating отменяется; вкладки без скролла (видимая геометрия экспонируется);
  `DockUiState::new` использует валидный default-конфиг, кастом — через
  `with_config*`.
Основание: `docs/UI_RESEARCH.md`, ADR-012 (dock = binary split tree + tabs +
floating, drag-to-dock/float, сплиттеры), UI-053 (`ui_dock.rs` — модель/JSON
в main), UI-050 (`ui_core.rs` — `UiDrawList`/Rect/Vec2/Color/UiError),
UI-054a (`ui_render.rs` — headless проверка), `ui_ga.rs` (GA-камера/геометрия
при необходимости). Зависит от UI-053/UI-050/UI-054a.

## Цель
1. Минимально расширить модель `ui_dock.rs` для интерактивного resize и
   hit-test сплиттеров/листьев (без ломки существующего API/JSON):
   - путь узла дерева `DockPath`/`Vec<bool>` (false = first, true = second;
     пустой путь = корень);
   - `DockSplitter { path: Vec<bool>, dir: SplitDir, rect: Rect (в координатах
     viewport, тонкая полоса вокруг границы сплита), ratio: f32 }`;
   - `DockLayout::splitter_handles(viewport: Rect) -> Result<Vec<DockSplitter>,
     DockError>` — детерминированный обход дерева, вычисляет split-rect и
     rect'ы сплиттеров (толщина, например `SPLITTER_THICKNESS = 6.0`,
     центрирована на границе; задокументируй);
   - `DockLayout::set_split_ratio(path: &[bool], ratio: f32) -> Result<(),
     DockError>` — находит split по пути, проверяет конечность, clamp в
     `MIN_RATIO..=MAX_RATIO` (или ошибка на NaN -> `InvalidRatio`), меняет
     ratio; неизвестный путь/лист -> `UnknownSplit`/ошибка без мутации;
   - `DockLayout::leaf_at(viewport, point) -> Result<Option<DockPlacement>,
     DockError>`/`tab_at`? — hit-test листа в точке (для drag-to-dock);
   - тесты на handles/set_split_ratio/leaf_at (точные rect'ы, изменение
     layout после resize, ошибки без мутации, JSON round-trip не ломается).
2. Новый модуль `3tone/rust/src/ui_dock_ui.rs` (+ строка в `lib.rs`):
   **headless-взаимодействие + построение `UiDrawList`** для dock (без
   немедленного GL):
   - `DockUiState`/`DockView`:
     * владеет `DockLayout` (или ссылка? — владение удобнее: `new(layout,
       tab_bar_height=28.0, tab_width=120.0, close_button=18.0)` с
       валидацией) + `active_drag: Option<...>`;
     * `build_draw_list(&self, viewport: Rect, ppp: f32) -> Result<UiDrawList,
       DockUiError>`: фон листьев, полоса табов (`Hud`-подобные прямоугольники
       `UiShader::Rect`, atlas 0, цвета из темы/констант — можно
       параметризовать `DockStyle`), активная вкладка выделена, кнопка
       закрытия (крестик из 2 тонких rect'ов или квадрат), сплиттеры, плавающие
       панели (рамка + title bar), поверх — рамка/подсветка drop-target при
       drag-to-dock; координаты в физических px через `ppp` (логика
       viewport/табов — логические px); `text`/подписи не растеризуются —
       возвращать/экспонировать `tab_rects`/`splitter_rects`/`floating_rects`
       для фронтенда/текста (или метод `hit_tests`);
     * **hit-test/интеракции** (экранные логические координаты):
       `pointer_down(viewport, point) -> Result<DockUiEvent/DockUiResponse,
       DockUiError>`: нажатие на сплиттер начинает resize-drag (запоминает
       path/offset), на вкладку — активирует/фокусирует (`activate_tab`),
       на крестик вкладки — закрывает (`close_panel`), на title-bar
       плавающей панели — начинает перетаскивание floating, на тело
       плавающей — фокус;
       `pointer_move(viewport, point)`: обновляет resize (ratio по
       координате с учётом split rect, clamp), перетаскивание floating
       (сдвиг rect с clamp/без? — задокументируй), drag вкладки/панели
       (если панель/вкладка тащится: отслеживать drop-target лист под
       курсором, при отпускании над другим листом — `move_tab`; над пустым
       местом/вне доков — `float_panel(panel, rect)`; иначе отмена);
       `pointer_up(viewport, point) -> Result<DockUiResponse, DockUiError>`
       (завершает drag, возвращает событие/изменение);
       `cancel_drag()`;
       `is_dragging()`, `drag_preview()` (для отрисовки);
       `layout(&self) -> &DockLayout` / `into_layout()`
     * события/ошибки `DockUiError: Display + Error + source` (+
       From<DockError>/From<UiError>): невалидные конфиги/координаты/NaN/
       неизвестные цели — без паник/частичных мутаций (по возможности
       транзакционно).
   - Взаимодействие должно реально менять `DockLayout` (resize ratio,
     activate tab, close tab, move tab/dock, float/dock) — не заглушки;
     тесты на сценарии: сплиттер drag меняет layout соседей; клик по вкладке
     активирует; close убирает панель/схлопывает лист; drag вкладки в другой
     лист переносит; drag вкладки вне доков делает floating с rect; drag
     floating/title-bar двигает rect; drop floating на лист docks; неверные
     координаты/NaN -> ошибка без мутации; `build_draw_list` даёт валидный
     `UiDrawList` (`list.validate()`), содержит батчи Rect в разумном
     порядке; headless-рендер `ui_render::render_to_texture` для визуальной
     проверки (несколько пикселей/детерминизм) — если просто.
3. **Оформление**: doc-комментарии на английском; контракт координат
   (логические px, ppp), размеры табов/сплиттеров/close, порядок
   topmost/hit-test (floating > splitter > tab > close? — задокументируй),
   политика drag, лимиты/ошибки. Файлы: `3tone/rust/src/ui_dock.rs` (минимальные
   расширения), новый `3tone/rust/src/ui_dock_ui.rs`, строка в `lib.rs`; другие
   файлы/docs/CHANGELOG/README не трогать. MSRV 1.70, zero-deps, без
   `unsafe`/`#[allow]`/`unwrap()`/`panic!` в библиотечном коде. Локально:
   rustfmt изменённых файлов, `cargo test --lib ui_dock::`, `cargo test --lib
   ui_dock_ui::`, `cargo test --lib`, `cargo check`, `cargo clippy --lib
   --tests -- -D warnings` (0 ошибок). Полные гейты не запускай. Отчёт по
   Agents.md с временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне разрешённого
  объёма.
- «UI» без реальных изменений в `DockLayout`, resize/drag/close/dock/float
  не работают, hit-test не учитывает floating/сплиттеры/табы, паники на
  пустом дереве/NaN/неизвестной панели, `build_draw_list` невалиден/
  игнорирует ppp/clip, ломается существующий JSON/API `ui_dock`.
- Тесты только на happy path; нет проверок сценариев drag/resize/close/float,
  ошибок без мутации, детерминизма/валидности draw list.

## Не-цели
- GL-рендер доков/полный редактор с панелями-контентом (только dock UI
  draw list + headless); текстовый рендер подписей табов (через ui_text
  позже/фронтенд); изменение JSON-схемы без необходимости (если добавляются
  поля — версия/тесты); UI-057 node editor уже есть.
