# UI-052 — `ui_immediate`: immediate-mode виджеты поверх `ui_core` (меню/редактор)

Статус: done (принято 30.12.2026 после ревью и доработки: убран трюк
`type Bool = bool`, Response/Interaction переведены на битовые флаги).
Получено: 2026-12-30 01:02 GMT+3 (системно 00:59). Возвращено: 2026-12-30
01:05 GMT+3. Длительность (факт): ~5–6 мин.

## Результат приёмки
- `ui_immediate.rs`: `Ui` (memory/theme/draw_list/id_stack/frame state),
  `begin_frame`/`end_frame` (повторный begin/end без begin ->
  `InvalidFrameState`, очистка draw list с сохранением capacity, сброс
  id-стека, Tab/Shift+Tab по focus_order прошлого кадра, потеря фокуса окна
  сбрасывает hover/capture/pressed/drag и игнорирует ввод), `push_id`/
  `pop_id`/`current_id` (FNV-1a 64 + UiId::derive, дубликат ключа ->
  `DuplicateWidget` до мутаций, лимит глубины 1024/widgets).
- `Response` с `ResponseFlags` (публичные константы HOVERED/PRESSED/CLICKED/
  FOCUSED/DISABLED/CHANGED + bitops) и методами `hovered()/pressed()/
  clicked()/focused()/disabled()/changed()`; внутренний `Interaction` — тоже
  битовая маска (без `type Bool`/`#[allow]`).
- `button` (hover/press/click только Down+Up на том же виджете, release
  снаружи/Up без press не кликают, focus по press, Enter/Space по focus,
  disabled, тема button colors + focus accent, draw rect_logical с DPP,
  порядок вызовов), `checkbox` (клик/Enter/Space переключает, changed только
  в кадр изменения, box+индикатор), `slider` (валидация finite/min<max/span,
  clamp value, drag через capture с обновлением вне rect, завершение Up,
  один активный drag, Left/Right шагом span/100, Home/End, track/fill/handle,
  disabled).
- Соглашения: координаты/rect логические, отрисовка `UiShader::Rect` atlas 0
  через `rect_logical`, Enter/Space каждое KeyDown — активация (флага repeat
  в UiInput нет), slider `clicked=false` (`pressed`=dragging, `changed`),
  потеря фокуса окна сохраняет логический keyboard focus, но игнорирует ввод.
- 22 теста `ui_immediate::` (button состояния/цвета/DPP/порядок/release
  снаружи; focus/Tab/Enter/Space 2 кадра; checkbox toggle/changed/disabled;
  slider drag/clamp/capture вне rect/disabled/клавиатура/ошибки; id-стек;
  lifecycle; draw_list.validate(); ResponseFlags/bitops); `cargo test --lib`
  — 433 passed; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок;
  в библиотечной части нет allow/unwrap/panic/unsafe/TODO.
- Дальше: UI-051b — текст `ui_text` → `UiDrawList`/атласы для подписей меню;
  UI-054b — GL-адаптер UI; UI-053 dock; DEMO-002.
Основание: `docs/UI_RESEARCH.md`, ADR-012, `docs/tasks/UI-051-057-plan.md`,
DEMO-002 (`docs/DEMOS.md` — главное меню). Зависит от UI-050 (`ui_core.rs`),
UI-051 (`ui_text.rs`), UI-054a (`ui_render.rs`) — все в main.

## Цель
Новый zero-dependency модуль `3tone/rust/src/ui_immediate.rs`: immediate-mode
контекст `Ui` поверх `ui_core` (`UiMemory`, `IdStack`, `UiTheme`,
`UiDrawList`) для меню/редактора: базовые виджеты **button / checkbox /
slider** + служебные `begin_frame/end_frame`, id-стек, фокус/Tab/Enter/Space,
hover/press/click/drag, disabled, тема, отрисовка прямоугольников в
`UiDrawList` (текст рисуется отдельно через `ui_text`/`ui_render` — UI-051b;
в этой задаче текст не растеризуется, виджеты возвращают `Response` и рисуют
фон/индикаторы). Никаких глобальных синглтонов/строковых `Context::state`.

## Объём (новый файл `3tone/rust/src/ui_immediate.rs` + одна строка
`pub mod ui_immediate;` в `lib.rs`; другие файлы не трогать)
1. **Тип `Ui`** (имя может быть `ImmediateUi`/`Ui` — выбери и задокументируй;
   `Ui` удобно для DEMO-002):
   - поля: `memory: UiMemory`, `theme: UiTheme`, `draw_list: UiDrawList`,
     `id_stack: IdStack`, состояние текущего кадра (указатель/кнопки/события
     кадра/`pixels_per_point`/список focusable-id за кадр/`previous_focus_order`/
     активный slider-drag и т.п.), `frame_active: bool`.
   - `new(theme: UiTheme) -> Result<Self, UiError>` (валидировать тему),
     `with_default_theme() -> Self` (UiTheme::dark() или Default),
     геттеры/сеттеры `theme()/set_theme(theme) -> Result`,
     `memory()/memory_mut()`, `draw_list()/draw_list_mut()`,
     `begin_frame(&mut self, input: &UiInput) -> Result<(), UiError>`:
     * ошибка, если предыдущий кадр не завершён (`InvalidFrameState` или
       аналог); вызывает `memory.begin_frame(input)`, очищает draw list с
       сохранением capacity, сбрасывает id_stack к root, сохраняет
       viewport/ppp/указатель/кнопки/события текущего кадра;
     * обрабатывает **Tab/Shift+Tab** по `previous_focus_order` (циклический
       переход фокуса; если порядок пуст — без изменений) и фокус по
       клику/фокусу окна; при `window_focused=false`/FocusLost виджеты не
       получают hover/click? (реши и задокументируй: при потере фокуса
       сбрасывать pressed/drag, ввод игнорировать);
     * `end_frame(&mut self) -> Result<(), UiError>`: `memory.end_frame()`,
       сохраняет текущий список focusable-id как `previous_focus_order`,
       сбрасывает per-frame состояние, `frame_active=false`; повторный вызов
       без begin — ошибка/безопасный no-op (задокументируй).
   - **ID**: `push_id(seed: u64) -> Result<(), UiError>` / `pop_id() ->
     Result<(), UiError>` (через `IdStack`), `current_id() -> Result<UiId,
     UiError>`; виджеты принимают `key: &str` и строят детерминированный
     `UiId` от текущего id + стабильного хеша ключа (например FNV-1a 64;
     без `RandomState`/времени); одинаковые ключи в разных `push_id` дают
     разные id; дубликат ключа в одном кадре — детерминированно (либо
     ошибка `DuplicateWidget`/эквивалент, либо перезапись — выбери и
     задокументируй; предпочтительно не паниковать).
2. **Виджеты** (все принимают `key: &str`, `rect: Rect` в **логических**
   пикселях; валидируют rect/finite; `enabled: bool`; возвращают
   `Response`):
   - `Response { id: UiId, rect: Rect, hovered: bool, pressed: bool,
     clicked: bool, focused: bool, disabled: bool, changed: bool }`
     (Clone+Copy/Debug/PartialEq; при желании `double_clicked`/`active`).
   - `button(&mut self, key: &str, rect: Rect, enabled: bool) ->
     Result<Response, UiError>`:
     * hover: указатель внутри rect и не disabled (и окно в фокусе);
     * press: PointerDown primary внутри rect (в кадре или удержание);
       click: primary PointerUp внутри rect, если этот виджет был нажат
       (press на этом же виджете, не release снаружи);
     * фокус: клик по focusable-виджету ставит `memory.focused`;
       Enter/Space (KeyDown) при `focused` и enabled -> `clicked=true`
       (и `pressed` на время удержания? задокументируй: clicked по edge
       KeyDown без повтора или с повтором — выбери детерминированно);
     * disabled: не реагирует на ввод, рисуется disabled-цветом,
       `hovered/pressed/clicked=false`;
     * отрисовка: фон (normal/hover/active/disabled из `theme.colors`),
       опционально рамка/фокус-обводка (несколько `rect`/`rect_outline`,
       `UiShader::Rect`, atlas_id 0), в `draw_list` через `rect_logical`
       (масштаб `pixels_per_point` из input); порядок отрисовки — порядок
       вызовов виджетов.
   - `checkbox(&mut self, key: &str, rect: Rect, value: &mut bool,
     enabled: bool) -> Result<Response, UiError>`:
     * клик переключает `*value`, `changed=true`; Enter/Space при фокусе тоже;
     * рисует box + заполнение/галочку (прямоугольники/полосы), состояние
       checked/disabled/hover;
     * тот же hover/press/focus/disabled-контракт.
   - `slider(&mut self, key: &str, rect: Rect, value: &mut f32, min: f32,
     max: f32, enabled: bool) -> Result<Response, UiError>`:
     * валидация: `min/max/value` finite, `max > min`, rect валиден; иначе
       `UiError`/типизированная ошибка (не паника); вход `value` клампится в
       `min..=max` при изменении (или сразу, задокументируй);
     * PointerDown primary внутри rect начинает drag (захват через
       `memory.set_capture`/`capture`, сохраняя pointer/offset), движение
       указателя обновляет значение пропорционально x в `rect.min.x..
       rect.max.x` (с учётом `pixels_per_point`? rect логический, pointer
       логический — ок), PointerUp завершает drag; disabled не реагирует;
     * клик/перетаскивание меняет `value`, `changed=true` при изменении;
       `Response.pressed = dragging`; клавиатура Left/Right/Home/End при
       фокусе (шаг `(max-min)/100` или 10% — задокументируй) — желательно;
     * рисует track/fill/handle (rects), состояния disabled/hover;
     * один активный slider-drag; перехват указателя не ломает кнопки/чекбоксы.
3. **Тема/отрисовка**: использовать существующие поля `UiTheme`/`UiColors`
   (посмотри `ui_core.rs`: accent/bg/surface/text/border/disabled и т.п.;
   если нужного токена нет — используй ближайший, не меняя `ui_core.rs`).
   Все прямоугольники — `UiShader::Rect`, atlas_id `0`; координаты
   логические -> физические через `rect_logical` с `pixels_per_point`.
   `draw_list` доступен вызывающему для добавления текста/иконок и передачи
   в `ui_render`/UI-054b.
4. **Тесты** (`#[cfg(test)]`, headless через синтетический `UiInput`, без
   окна/потоков/времени; строгие):
   - button: normal -> hover -> press (PointerDown) -> click (PointerUp
     внутри) возвращает clicked один раз; release снаружи -> нет click;
     disabled не реагирует/не hover; тема меняет цвета в draw_list (normal
     vs hover/active/disabled); ppp=2 -> физические координаты квадов в 2
     раза больше логических; порядок виджетов/батчей сохраняется;
   - keyboard focus/Tab: два-три focusable button, Tab циклически меняет
     `memory.focused` (по списку прошлого кадра; проверь 2 кадра), Enter и
     Space активируют focused -> clicked, disabled не активируется, клик
     мышью ставит фокус; Shift+Tab назад (если реализовано — да);
   - checkbox: клик/Enter переключает true<->false, changed только при
     изменении, disabled не меняет; draw_list содержит индикатор checked
     (разные квады/цвета для true/false);
   - slider: PointerDown внутри + перемещение -> значение по формуле
     (минимум/середина/максимум, клампы при выходе за границы), changed
     корректен, PointerUp завершает drag; drag вне rect продолжает
     обновление (capture); disabled не реагирует; ошибки NaN/Inf/min>=max/
     value вне диапазона (политика); Left/Right/Home/End при фокусе (если
     реализованы);
   - id-стек: одинаковый key в разных `push_id` -> разные id; разные key ->
     разные id; pop на пустом -> ошибка; детерминизм;
   - frame lifecycle: begin/end, повторный begin без end -> ошибка,
     end без begin -> ошибка/no-op по контракту; `memory.rollback` не
     ломается; потеря фокуса окна сбрасывает pressed/drag;
   - `draw_list` валиден (`list.validate()`), resp/метрики finite,
     отсутствие `unwrap()`/`panic!`/`unsafe`/`#[allow]` в библиотечном коде;
     `cargo test --lib` зелёные; `cargo clippy --lib --tests -- -D warnings`
     — 0 ошибок.
5. **Оформление**: doc-комментарии на английском; контракт логических
   координат/DPP, focus/Tab/Enter, click/drag/capture, политика disabled/
   focus-loss, хеш ключей — в module docs. Файлы только `ui_immediate.rs` +
   строка в `lib.rs`; не трогай docs/CHANGELOG/README/другие модули.
   MSRV 1.70. Локально: rustfmt, `cargo test --lib ui_immediate::`,
   `cargo test --lib`, `cargo check`, `cargo clippy --lib --tests -- -D
   warnings`. Полные гейты не запускай. Отчёт по Agents.md с временем,
   соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне
  `ui_immediate.rs`/`lib.rs`.
- Виджеты без реального hover/press/click/focus/disabled/drag, клик по
  любому PointerUp без проверки press, отсутствие draw-вывода/тем/масштаба
  DPP, паники на NaN/пустом id-стеке/disabled, координаты физические вместо
  логических (или наоборот) без документации.
- Тесты только на happy path; нет тестов на release снаружи, Tab/Enter,
  disabled, slider drag/clamp, ошибки, детерминизм.

## Не-цели
- Текст/шрифты внутри виджетов (UI-051b/UI-054b: интеграция `ui_text` +
  атласов в `UiDrawList`); dock/tabs/menus/scroll/text-edit (UI-053+);
  GL-адаптер (UI-054b); HUD retained (UI-055+); DEMO-002 (после UI-052/054b).
