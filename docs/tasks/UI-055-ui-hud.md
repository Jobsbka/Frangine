# UI-055 — `ui_hud`: retained HUD-дерево (generational arena), layout, hit-test, JSON

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 01:32 GMT+3. Возвращено: 2026-12-30 01:35 GMT+3.
Длительность (факт): 3 мин.

## Результат приёмки
- `ui_hud.rs`: generational `HudNodeId` (index+generation, free-list,
  рекурсивное удаление поддеревьев, stale/unknown -> ошибка, переиспользование
  слота с новой генерацией), `HudNode`/`HudNodeSpec`/`HudLayout`
  (`Anchor`/`Row`/`Column`), `HudAlign`, `HudStyle` (background/text_color/
  padding/border), `HudPlacement`, `HudError` (Display+Error+source(JsonError)
  +From<JsonError/UiError>); лимиты MAX_NODES=4096/MAX_DEPTH=32/MAX_CHILDREN=
  256/MAX_TEXT_BYTES=4096; мутации валидируют/резервируют до изменения
  состояния.
- `layout(viewport)`: pre-order roots/children, скрытые узлы/поддеревья
  пропускаются; Anchor Start/Center/End+offset/size без clamp; Row/Column
  flex без wrap/grow/cross-align (контейнер занимает viewport/остаток,
  Anchor-дети в flex используют только `size`, gap/padding учитываются,
  переполнение -> `InvalidSize`); placements сортируются по z стабильно;
  `hit_test` — topmost интерактивный в обратном порядке отрисовки,
  visible/interactive/z, включительная граница, NaN/Inf -> ошибка;
  `to_draw_list`/`draw_list` — фоны/рамки в порядке отрисовки, текст в
  placements.
- JSON schema 1: плоский список с временными id/parent (pre-order),
  произвольный порядок записей при загрузке, строгая проверка ключей/типов/
  версии/цветов/чисел/размеров/дублей/циклов/глубины/лимитов, транзакционная
  сборка; id после загрузки выделяются заново с сохранением структуры/
  порядка/данных; round-trip через `crate::json`.
- 20 тестов `ui_hud::` (арена/stale/generational reuse/лимиты/атомарность,
  Anchor точные rect'ы, Row/Column+gap/padding+вложенность, visible, z/
  порядок/детерминизм/ошибки viewport, hit-test topmost/границы, JSON
  round-trip/отказы, Display/Error/source); `cargo test --lib` — 518 passed;
  `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
- Задокументированные ограничения: нет wrap/grow/shrink/cross-axis
  выравнивания; Anchor-дети в flex игнорируют alignment/offset; узлы с
  детьми обязаны быть Row/Column; Anchor-корни не клампятся к viewport
  (hit-test ограничен viewport); `HudStyle::padding` — визуальные метаданные,
  не layout; id после from_json новые (структура/порядок сохранены).
Основание: `docs/UI_RESEARCH.md`, ADR-012 (HUD = собственное retained-дерево,
не ECS-дерево; generational `UiNodeId`, typed components, layout
measure/arrange, детерминизм, JSON), `docs/tasks/UI-051-057-plan.md` (UI-055).
Зависит от UI-050 (`ui_core.rs`: Rect/Vec2/Color/UiError), `crate::json`.
Анимации/переходы/биндинги (UI-056) — отдельно; отрисовка — через
`ui_render`/`submit_ui` (предоставить `HudDrawList`/квады или интеграцию
позже; минимум — layout placements + `to_draw_list` текст/прямоугольники).

## Цель
Новый zero-dependency модуль `3tone/rust/src/ui_hud.rs`: retained-модель
игрового HUD: узлы в generational-арене (`HudNodeId`), typed-компоненты
(видимость, layout-box, стиль, текст, флаг интерактивности/клика), дерево
родитель→дети с удалением/перепривязкой, детерминированный layout
(anchor + flex row/column), hit-test/клик topmost, сериализация JSON schema 1
через `crate::json`. Без зависимостей/паник; headless-тесты.

## Объём (новый файл `3tone/rust/src/ui_hud.rs` + одна строка
`pub mod ui_hud;` в `lib.rs`; другие файлы не трогать)
1. **Типы**:
   - `HudNodeId` (generation+index, Copy/Eq/Hash/Ord; stale id после
     удаления -> `HudError::StaleNode`/`UnknownNode`; без паники).
   - `HudNode` (приватные поля/геттеры): `parent: Option<HudNodeId>`,
     `children: Vec<HudNodeId>`, `visible: bool`, `layout: HudLayout`,
     `style: HudStyle`, `text: Option<String>` (или `HudText`),
     `interactive: bool`, `z: i32` (порядок отрисовки/хит-теста),
     `anchor: HudAnchor`/`size: HudSize` — продумай минимальный, но
     достаточный набор; лимиты: `MAX_NODES = 4096`, `MAX_DEPTH = 32`,
     `MAX_CHILDREN = 256`, `MAX_TEXT_BYTES = 4096`.
   - `HudLayout`/`HudBox`: варианты:
     * `Anchor { horizontal: Start/Center/End, vertical: Start/Center/End,
       offset: [f32;2], size: [f32;2] }` — абсолютное размещение
       относительно viewport (Start=0, Center=(viewport-size)/2,
       End=viewport-size; offset добавляется; clamp в viewport или без clamp
       — задокументируй; отрицательные размеры -> ошибка);
     * `Row { gap: f32, padding: f32 }` / `Column { gap, padding }` —
       flex-контейнер: дети с фиксированными `size` (или `grow`?) —
       выбери простую детерминированную модель: например, контейнер
       размещает детей последовательно по main-axis с gap/padding, дети
       имеют собственные `HudBox` (Anchor не используется внутри flex или
       используется как фикс. размер `[w,h]`); поддержать `Fill`/`CrossAlign`
       минимально или явно задокументировать ограничения; если сложно —
       только Anchor-дети + Row/Column с фикс. размерами;
     * `Hidden`/просто visible=false — поддерево не участвует в layout/hit.
   - `HudStyle`: `background: Color` (или Option), `text_color: Color`,
     `padding: f32`, `border`? — валидация finite; `Default`.
   - `HudTree` (арена + корни): `new()`, `add_node(parent: Option<HudNodeId>,
     spec: HudNodeSpec) -> Result<HudNodeId, HudError>`,
     `remove_node(id) -> Result<(), HudError>` (рекурсивно удаляет детей или
     перепривязывает? — рекурсивное удаление всего поддерева, освобождение
     слотов; stale id становится недействительным; лимиты/глубина проверяются
     до мутации), `set_visible`, `set_text`, `set_style`, `set_layout`,
     `node(id) -> Result<&HudNode, HudError>`, `children(id)`,
     `roots()`, `len()/is_empty()`; операции атомарны при ошибке.
   - `layout(&self, viewport: Rect) -> Result<Vec<HudPlacement>, HudError>`:
     `HudPlacement { node: HudNodeId, rect: Rect, text: Option<&str>? (или
     clone), style: HudStyle, z: i32 }` — детерминированный обход
     корней/детей в порядке добавления; невидимые узлы и их поддеревья
     пропускаются; Anchor относительно viewport; Row/Column раскладывают
     детей; проверить: rect'ы finite/в пределах/без паник, при
     viewport слишком малом — clamp/ошибка по политике; возвращать
     в порядке отрисовки (z ascending, stable tie-break по порядку
     обхода/ID) или документировать.
   - `hit_test(&self, viewport: Rect, point: Vec2) -> Result<Option<HudNodeId>,
     HudError>`: topmost интерактивный узел (учёт z и порядка отрисовки:
     больший z/позже добавленный выше; невидимые/неинтерактивные
     пропускаются; точка в rect включительно); `click(...)` можно не делать
     — достаточно hit_test (frontend сам обрабатывает press/click).
   - `to_draw_list`/`quads`? — опционально: helper `draw_list(&self,
     viewport) -> Result<UiDrawList, HudError>` для Rect-фонов/рамок (без
     текста; текст через ui_text позже) — если просто, добавь; иначе
     задокументируй, что отрисовка — на стороне фронтенда по placements.
   - `HudError: Display + Error + source(JsonError)` (+ From<JsonError>/
     From<UiError>): `UnknownNode`, `StaleNode`, `DepthExceeded`,
     `TooManyNodes`, `TooManyChildren`, `InvalidRect`, `InvalidSize`,
     `InvalidText`, `NonFinite`, `Json(JsonError)`/`InvalidJson`,
     `UnsupportedSchema`, `AllocationFailed` — без паник.
2. **JSON** `HudTree::to_json/from_json/to_json_str/from_json_str` (schema 1):
   `{"schema":1,"nodes":[{"id":..., "parent":<id|null>, "visible":bool,
   "layout":{...}, "style":{...}, "text":<string|null>, "interactive":bool,
   "z":int}]}` (или вложенное дерево — выбери и задокументируй; плоский
   список с parent проще и устойчив к порядку; id можно как временные
   индексы/последовательные u64, при загрузке проверить
   уникальность/parent/циклы/глубину/лимиты/типы/неизвестные ключи/версию,
   построить арену заново; ошибка не оставляет частичного дерева);
   round-trip сохраняет структуру/стили/текст/видимость/interactive/z/layout
   (f32 precision как в ui_dock/ga_field). Строгий разбор.
3. **Тесты** (`#[cfg(test)]`, headless):
   - арена: add/remove/stale id/generational reuse (после remove новый id не
     равен старому), лимиты nodes/depth/children, атомарность ошибок;
   - layout: Anchor TopLeft/Center/BottomRight с offset/размерами (точные
     rect'ы на viewport 1000×600), Row/Column с gap/padding и вложенными
     контейнерами, visible=false скрывает поддерево, порядок placements/z,
     детерминизм, viewport InvalidRect/NaN, слишком маленький viewport;
   - hit_test: topmost по z/порядку, невидимые/неинтерактивные
     пропускаются, граница включительно, точка вне -> None, stale id не
     ломает;
   - JSON round-trip (дерево/стили/текст/разные layout-варианты), отказы:
     schema=2, неизвестный ключ/kind/тип, дубликат id, parent-цикл,
     несуществующий parent, глубина/лимиты, битые размеры/цвета;
     `HudError: Display + Error + source`; детерминизм;
   - отсутствие panic/unwrap/unsafe/allow в библиотечном коде; `cargo test
     --lib` зелёные; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
4. **Оформление**: doc-комментарии на английском; контракт layout/anchor/
   flex/порядка отрисовки/JSON — в module docs. Файлы только `ui_hud.rs` +
   строка в `lib.rs`; не трогай docs/CHANGELOG/README/другие модули;
   MSRV 1.70; локально: rustfmt, `cargo test --lib ui_hud::`, `cargo test
   --lib`, `cargo check`, `cargo clippy --lib --tests -- -D warnings`.
   Полные гейты не запускай. Отчёт по Agents.md с временем, соглашениями и
   рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `ui_hud.rs`/
  `lib.rs`.
- Плоский список без дерева/parent/удаления/поколений, layout с
  перекрытиями/NaN/паникой, hit-test без учёта z/visible/interactive,
  нестрогий JSON/частичные мутации, потеря текста/стилей при round-trip.
- Тесты только на happy path; нет тестов на stale id/лимиты/JSON-отказы/
  layout/hit-test/ошибки/детерминизм.

## Не-цели
- UI-056 анимации/состояния/твины/переходы/биндинги к ECS/графу;
  текст/шрифтовой рендер внутри `ui_hud` (через ui_text/фронтенд позже);
  сетка/grid layout (если не успевается — задокументировать); dock/editor.
