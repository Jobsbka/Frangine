# UI-053b — Dock UI: отрисовка split-дерева/табов/сплиттеров, drag/resize/float

Статус: todo (готово к передаче субагенту 30.12.2026 13:00). P1.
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
