# T-065b — UI-диалог: панель диалога на `ui_immediate`/`ui_text`/`UiDrawList`

Статус: done (принято 30.12.2026 после ревью в основном дереве после T-064;
полные гейты — в конце смены). Получено: 2026-12-30 15:54 GMT+3.
Возвращено: 2026-12-30 16:07 GMT+3. Длительность (факт): 13 мин.

## Результат приёмки (T-065b)
- `ui_dialogue.rs` (новый модуль, `pub mod ui_dialogue;` в `lib.rs`):
  `DialogueUiConfig` + `PanelAnchor` (высота/ширина/поля/портрет/шрифты/
  max_text_lines=4/max_visible_choices=6/max_text_chars=2048/цвета;
  validate -> `DialogueUiError::{NonFinite,InvalidConfig,TooManyChoices}`);
  `DialogueUi` (alias `DialoguePanel`): new/with_config/set_config/reset/
  selected_choice/is_open/current_node/layout_rebuilds/atlases/
  texture_assets/cached_lines/cached_choice_labels/panel_rect/
  next_button_rect/choice_rect/visible_choice_count; `draw(ui,input,viewport,
  font,session)` и `draw_to_draw_list(list,input,viewport,font,session)`;
  `DialogueUiFrame { consumed_input, action, events, finished, current_node }`,
  `DialogueUiAction { Advance, Select(usize), Cancelled }`.
- Ввод: клики primary press+release (hover/selected/disabled), Enter/Space
  (страница/подтверждение), стрелки вверх/вниз (пропуск disabled, wrap),
  Digit1..9 (недоступные игнорируются), Esc -> Cancelled без мутации сессии;
  consumed_input только внутри панели; вызовы session.advance_page/
  select_choice; события из DialogueStep возвращаются один раз; ошибки
  транзакционны.
- Отрисовка: фон/рамка/портрет-инициал/спикер/страницы/перенесённый текст/
  choices с номерами/hover/selected/disabled/скроллбар при >max_visible/
  кнопка Next/подсказка; клип по панели; UiDrawList::validate проходит;
  кэш по сигнатуре view/размеру/DPI/шрифту/конфигу (layout_rebuilds),
  без аллокаций на повторном кадре (кроме current_node по контракту);
  переносы по словам/символам/длинным словам/`\n`/юникоду (chars),
  обрезка `…`/`...`, `TextTooLong`.
- `DialogueUiError` (Clone/Debug/PartialEq/Display+Error+source; варианты
  InvalidConfig/NonFinite/ZeroViewport/TextTooLong/TooManyChoices/Dialogue/
  Ui/Text; From<DialogueError/UiError/UiTextError/DialogueTextError>).
- 22 headless-теста (конфиг/ошибки/Display+source; переносы/кириллица/
  многоточие/пустой/длинный текст; реальный JSON-граф T-065: страницы/End,
  клики/Enter/Space/цифры/стрелки, unavailable, события EmitEvent/on_enter
  один раз, флаги/переменные, Esc; повторный draw/кэш/события; смена узла/
  страницы/viewport/шрифта/конфига; UiDrawList/атласы/цвета; viewport
  1280×720/800×600/320×240/100×80; >max_visible_choices; TextTooLong;
  missing glyphs; 100 итераций детерминизма; реальный segoeui.ttf
  graceful skip); `cargo test --lib ui_dialogue::` — 22 passed в основном
  дереве после принятия T-064; rustfmt ok.
- Замечания: `DialogueUiFrame::current_node: Option<String>` — аллокация на
  активный кадр по контракту API; атласы текста отдаются в draw list как
  metadata-only TextureRequest, пиксели — в `DialogueUi::atlases()`;
  интеграция в DEMO-003 и русские строки подсказок — LOC-001b/DEMO-003;
  `cargo clippy` в основном дереве проверить после фикса fbx.rs (T-062d).
Основание: T-065 (`dialogue.rs`: `DialogueSession`/`DialogueView`/`DialogueState`/
`DialogueStep`/`DialogueEvent`, принят `40fd434`), `docs/DEMOS.md` DEMO-003
(диалоговая система + UI), `docs/UI_RESEARCH.md`, существующие `ui_core.rs`
(`UiDrawList`, `UiInput`), `ui_immediate.rs` (`Ui`, `button`, `slider`),
`ui_text.rs` (`draw_text`/`layout_text`/`Font`/атласы), `ui_core::Rect`,
`ui_render.rs`/`Renderer::submit_ui` (граница — pixel draw list).
Зависит от T-065 (в main). Не MVP: полноценная переиспользуемая панель для
DEMO-003/редактора, доступность/клавиатура/мышь, zero-alloc на кадр
(кэш/предвыделенные буферы), типизированные ошибки.

## Цель
Новый модуль `3tone/rust/src/ui_dialogue.rs` (+ строка `pub mod ui_dialogue;`
в `lib.rs`; другие файлы не трогать): переиспользуемая UI-панель диалога,
которая рисует `DialogueView` (спикер, портрет-заглушка/инициал, текст
страницы с переносом строк, индикатор страниц, варианты ответов с
available/disabled, подсказка «Далее»), обрабатывает ввод клавиатуры/мыши
через `UiInput`/`ui_immediate` (клик по выбору/кнопке «Далее», клавиши
1..9 для выбора, Enter/Space — следующая страница/подтверждение, стрелки
вверх/вниз + Enter — навигация по выборам, Esc — закрыть/выйти из диалога
по согласованию с вызывающим), вызывает `DialogueSession::advance_page/
select_choice`, возвращает события/результат кадра для игры
(`DialogueUiFrame`/`DialogueUiAction`), кэширует разбивку/лейаут текста и
переиспользует буферы (без аллокаций на каждый кадр в горячем пути
рисования; аллокации — при смене страницы/узла/размера/шрифта), строгие
лимиты/ошибки, headless-тесты. Интеграция в DEMO-003/пример — отдельно.

## Объём (только `3tone/rust/src/ui_dialogue.rs` новый + `pub mod
ui_dialogue;` в `lib.rs`; другие файлы/docs не трогать)
1. **Конфиг/состояние:** `DialogueUiConfig` (Copy/Clone/Debug/PartialEq;
   `Default`): высота панели/поля/отступы/радиус? (если примитивы рисуют
   прямоугольники без скругления — просто rect), размер шрифта/межстрочный
   интервал, цвета (фон/рамка/текст/спикер/выбранный/недоступный/портрет),
   `max_visible_choices` (напр. 6; если choices больше — прокрутка/страница
   выбора или ошибка/ограничение; документировать + лимит), `panel_anchor`
   (снизу/центр/верх — или только нижняя панель + `Rect`), `show_portrait`,
   `width_ratio`/safe margins; `validate()` -> `DialogueUiError`
   (`InvalidConfig`, `NonFinite`, `ZeroViewport`, `TextLimited`, ...).
2. **`DialoguePanel`/`DialogueUi` (состояние панели):**
   - `new(config: DialogueUiConfig) -> Result<Self, DialogueUiError>` /
     `with_config`; хранит: выбранный индекс среди доступных choices,
     кэш последней страницы (node_id/page_index/session view signature,
     разбитые строки `Vec<String>`/`Vec<LineRange>` или индексы в тексте —
     предвыделенные `String`/буферы), кэш shaped-текста (если использовать
     `ui_text` shaping: `ShapedText`/`FontAtlas`? — изучить `ui_text.rs`;
     можно рисовать через `ui_text::draw_text` с `Font`, но для переноса
     строк нужен layout: `layout_text`/`shape_text` — изучить API; не
     ломать существующие); `reset()`; геттеры `selected_choice()`,
     `is_open()`/`current_node()`.
   - `pub fn draw(&mut self, ui: &mut Ui, viewport: Rect, font: &Font,
     session: &mut DialogueSession) -> Result<DialogueUiFrame,
     DialogueUiError>` (или эквивалент: `draw_to_draw_list` с `UiDrawList`
     + `UiInput`, если `Ui` неудобен для canvas/панели; можно использовать
     `ui.draw_list_mut()` для фона/текста/кнопок и `ui.button` для
     обработки кликов — главное вернуть результат действий и уметь
     тестировать headless без GPU):
     * если `session.view()` None (диалог закончен) — вернуть
       `DialogueUiFrame::finished`/`ended` (ничего не рисовать или
       закрыть панель); 
     * вычисляет rect панели/портрета/текста/choices в логических
       координатах viewport; рисует фон/рамку/портрет (процедурный
       прямоугольник/инициал спикера), имя спикера, текст текущей страницы
       (перенос по словам/символам с учётом ширины, максимум строк с
       обрезкой/многоточием или ошибкой `TextTooLong` — выбрать и
       задокументировать; без паник на длинном тексте), индикатор страниц
       (`page_index+1/page_count`), подсказку «Enter/Space — далее»,
       choices (только на последней странице и если choices не пусты;
       доступные — обычные, недоступные — приглушённые/некликабельные,
       выбранный — подсветка), портрет/инициал, опционально полоса
       прокрутки при > max_visible_choices (или лимит);
     * ввод: клик по доступному choice -> `select_choice(index)`; клик по
       «Далее»/Enter/Space на последней странице без choices -> если
       `advance_page` вернул WaitingForChoice — ничего; иначе переход;
       цифры 1..9 — выбор соответствующего доступного choice (нумерация
       отображается в UI, напр. `1. ...`); стрелки вверх/вниз меняют
       выбранный доступный choice (пропуская недоступные), Enter
       подтверждает выбранный; Esc -> `DialogueUiFrame::cancelled` (без
       мутации сессии или опционально закрыть — документировать; вызывающий
       решает); клики/клавиши не должны «проваливаться» в игру, если панель
       открыта (вернуть `consumed: bool`/`input_consumed`);
     * после `advance_page`/`select_choice` события из `DialogueStep`
       вернуть в `DialogueUiFrame { consumed_input: bool, action:
       Option<DialogueUiAction>, events: Vec<DialogueEvent>, finished:
       bool, current_node: Option<String> }` (аллокация events только при
       действии игрока; в кадре без действия — не аллоцировать;
       документировать); ошибки `DialogueError` -> `DialogueUiError::
       Dialogue(DialogueError)` (транзакционно, без частичных мутаций
       сессии/кеша; если выбор недоступен — просто игнор клика/ошибка по
       выбору, документировать);
     * кэш: если тот же node/page/размер/шрифт/конфиг — не пересобирать
       строки/лейаут (сравнение по ключу; проверить тестом/счётчиком
       перестроений `layout_rebuilds()` или по кэшу); при смене
       страницы/узла/размера — перестроить; без паник при пустом тексте/
       одном слове/длинном слове/пробелах/юникоде (chars, не байты).
   - **Отрисовка через `UiDrawList`:** использовать `ui_core` примитивы
     (`rect`, `rect_outline`, `quad`, `push_clip`) и `ui_text`
     (`draw_text`/`layout_text`/`shape_and_draw_text` — изучить точные
     сигнатуры; атласы/шрифт передаются вызывающим; если `draw_text`
     требует `FontAtlas` — использовать его; чтобы не усложнять DEMO-003,
     можно сделать функцию, принимающую `&Font` и рисующую в `UiDrawList`
     через `ui_text::draw_text`/`push_shaped_text`; проверить, что тексты
     видны в `UiDrawList`/software renderer).
   - `DialogueUiError` (Debug/Clone/PartialEq/Display+Error+source):
     `InvalidConfig`, `NonFinite`, `ZeroViewport`, `TextTooLong`,
     `TooManyChoices`, `Dialogue(DialogueError)`, `Ui(UiError)`,
     `Text(UiTextError)` (или аналоги, `source` для вложенных) — без паник.
3. **Тесты (`#[cfg(test)]`, headless, без окна/GPU):**
   - конфиг validate: нулевой/отрицательный размер, NaN/Inf, max choices 0,
     цвета/поля; `DialogueUiError` Display/Error/source;
   - Интеграция с реальным `DialogueSession` (JSON-граф из `dialogue.rs`):
     линейный диалог с 2 страницами -> draw -> клик/Enter `advance_page` ->
     следующая страница -> End/finished; выборы: доступный/недоступный
     (available=false рисуется, клик игнорируется/ошибка, эффекты не
     применяются), выбор кликом/цифрой/стрелками+Enter -> `select_choice`,
     события `EmitEvent` возвращены в `DialogueUiFrame.events` один раз,
     state/флаги изменены; переход к узлу с choices/next; `on_enter` события;
     Esc -> cancelled без мутации; повторный вызов draw на той же странице
     не дублирует события и не перестраивает лейаут (по счётчику/кэшу);
   - текст: разбивка по словам/длинному слову/юникоду (кириллица), переносы
     укладываются в ширину, пустой текст/одно слово, `TextTooLong`/
     многоточие; шрифт: использовать существующий TTF (найти в системе/
     `assets` или сгенерировать/сконструировать `Font` из тестовых данных
     `ui_text`-тестов — изучить, как тесты `ui_text` создают шрифт; если
     нужен реальный TTF — взять `C:\Windows\Fonts\segoeui.ttf` в тесте с
     graceful skip при отсутствии, НЕ коммитить бинарник; либо тестировать
     layout-часть без шейпинга + отдельный тест с Font при наличии);
     `UiDrawList` содержит непустые вершины/тексты/кнопки в ожидаемых
     прямоугольниках; клики в координатах choices/кнопки «Далее» работают
     (через `UiInput`/push_event + `begin_frame`/`end_frame` или `Ui` API);
   - размеры/масштаб: viewport 1280×720/800×600/маленький; клик вне панели
     не перехватывается; >max_visible_choices — прокрутка/лимит без паник;
     повторное использование панели на разных сессиях/узлах; детерминизм
     (одинаковый ввод -> одинаковый draw list/состояние); 100 итераций;
   - `cargo test --lib ui_dialogue::`, `cargo test --lib` (860+), `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` (0 ошибок; при чужих
     fbx-линтах — сообщить), rustfmt `rust/src/ui_dialogue.rs rust/src/lib.rs`.
     Полные гейты не запускай; commit не делай; отчёт по Agents.md.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe`/`#[allow]`/
  новые зависимости/правки вне `ui_dialogue.rs`/`lib.rs`.
- Панель рисует только текст без реального `DialogueSession`/кликов/выбора/
  условий/событий; choices всегда доступны/не проверяются; нет переноса
  строк/юникода (паника на длинном тексте); события дублируются/теряются;
  аллокации/пересборка лейаута на каждый кадр; паника при пустом view/нулевом
  viewport/отсутствии шрифта; нет клавиатуры/мыши; тесты только happy path/
  без реального графа T-065.

## Не-цели
- Интеграция в `examples/iso_rpg`/DEMO-003 (отдельная задача), портреты-
  картинки/озвучка/локализация/спикер-анимации, редактор диалогов, изменение
  `dialogue.rs`/`ui_immediate.rs`/`ui_text.rs` (если реально нужен маленький
  helper — обосновать в отчёте), шрифты-бинарники в репозитории.
