# UI-050 — `ui_core`: общий фундамент UI-систем

Статус: done (принято 30.12.2026 после ревью ветки Arena
`origin/arena/537077fc-frangine`, commit `346d369`, и доработки UI-050b).
P0. Основание: `docs/UI_RESEARCH.md`, `docs/ADR/ADR-012-ui-systems.md`.

## Результат приёмки
- `ui_core.rs` (ветка Arena, 7.3k строк): `UiId`/`IdStack`, `Vec2`/`Rect`/
  `Constraints`/`Transform2D`/`ClipRect`, `Color`, ввод `UiInput`/`UiEvent`/
  `PointerId`/`PointerButton`/`KeyCode`/`Modifiers`, `UiMemory` (checkpoint/
  rollback/виджеты/анимации/capture/scroll/текст), темы `UiTheme` с JSON
  round-trip через `json.rs`, `UiDrawList` (`UiBatch`/`UiVertex`/`UiQuad`/
  `TextureRequests`/`SideEffects`/лимиты), `UiRouter` (слои, modal, hover/
  press/drag/capture/focus/Tab/scroll/text, `DispatchSummary`).
- Ревью владельца нашло и UI-050b исправил: (1) `push_quad` сливает только с
  последним батчем при совпадении atlas/shader/scissor (порядок A,B,A
  сохраняется); (2) полноценный `clip_stack` с восстановлением предыдущего
  clip, `with_clip` восстанавливает глубину при ошибке/вложенных push;
  (3) удалены оба `#[allow]`: `InteractionState` — битовая маска с
  get/set/константами, `UiLimits::new(UiLimitsConfig)` вместо 8 аргументов.
- Проверки: `cargo test --lib ui_core::` — 28 passed, всего 391 lib-тест;
  `cargo clippy --lib --tests -- -D warnings` — 0 ошибок; в библиотечной
  части нет `#[allow]`/`unwrap`/`panic!`/`unsafe`/`TODO`.
- Задокументированные ограничения/дальше: `ui_core` пока использует свои
  2D-примитивы (`Vec2`/`Rect`/`Transform2D`), интеграция GA-адаптера T-053
  (`ui_ga.rs`) — T-053b; UI-рендер батчей в `Renderer` — UI-054; фронтенды
  (ui_immediate/dock/HUD/node_editor) — UI-052..057; `UiLimits::DEFAULT`
  используется в `UiDrawList::push_quad` (настраиваемые лимиты — при
  необходимости позже).

## Цель
Сделать общий zero-dependency слой между UI-подсистемами (редактор immediate,
игровой HUD retained, node editor) и нашим `Renderer`: нормализованный ввод,
ID/память, геометрию, draw list/батчи, side effects, темы, headless-тесты.
`ui_core` не знает, immediate или retained сверху, и не знает про GA.

## Объём (production-grade)
1. `UiInput`/`UiEvent`: pointer move/down/up, pointer id, wheel, key down/up,
   text, modifiers, focus gained/lost, viewport size, dt, pixels_per_point;
   без зависимости от ОС/GLFW; синтетический ввод для headless.
2. `UiId(u64)` иерархический детерминированный (`parent.hash(child_seed)`,
   явные ключи), IdStack; без коллизий в динамических списках при явных ключах.
3. `UiMemory` (retained-слой): hovered/pressed/focused/captured, drag state,
   scroll offsets, widget state map, animations map/hooks; begin_frame/
   end_frame/rollback/clear; корректность при пропаже/перестановке виджетов.
4. Геометрия: Rect/Vec2/Constraints/ClipRect, finite-валидация, пересечение/
   содержание, преобразования.
5. Input routing: приоритет слоёв, hover topmost, click capture, drag capture,
   focus/Tab-порядок, потребление событий (consumed), модальные/попап слои,
   статусы/ошибки.
6. Draw list: `UiDrawList { batches: Vec<UiBatch>, textures: TextureRequests,
   side_effects: SideEffects }`; `UiBatch { atlas_id, scissor (physical px),
   shader: Rect|Text|Sdf, vertices: Vec<UiVertex {pos,uv,color,flags}>,
   indices: Vec<u32> }`; команды quad/rect/clip; переиспользование буферов
   (clear/capacity), лимиты; `SideEffects` (cursor, clipboard, IME, focus
   request).
7. Темы/токены (цвета, отступы, радиусы, размеры текста, состояния
   normal/hover/active/disabled, scale), сериализация через собственный
   `json.rs` (без serde), JSON round-trip.
8. Headless: синтетический `UiInput` -> `UiDrawList`/состояния; тесты:
   hover/press/click/drag/capture, focus/Tab, scroll consumption, ID-иерархия,
   батчи/клип/индексы, лимиты/ошибки, темы JSON.

## Ограничения
- Только новый файл `3tone/rust/src/ui_core.rs` + одна строка `pub mod
  ui_core;` в `lib.rs` (если работа идёт от старого main без наших свежих
  коммитов — новый файл самодостаточен, использует только std и существующий
  `json.rs`). Не трогать docs/CHANGELOG/README/легаси/gres; без зависимостей,
  без `unsafe`, MSRV 1.70; без `unwrap()` в библиотечном коде, checked
  arithmetic, типизированные ошибки, doc-комментарии, нет TODO/заглушек.

## Критерии приёмки
- Локально `cargo test --lib ui_core::` и `cargo check` проходят; тесты
  покрывают успех/краевые случаи/ошибки.
- Строгое ревью владельца: API пригоден для трёх фронтендов; нет игрушечных
  заглушек; полные гейты — в конце смены.
