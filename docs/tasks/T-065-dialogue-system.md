# T-065 — Диалоговая система: JSON-схема, детерминированный state machine, условия/эффекты

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 14:44 GMT+3. Возвращено: 2026-12-30 15:03 GMT+3.
Длительность (факт): 19 мин (бесплатная модель
`opencode/deepseek-v4.1-flash-free#max`).

## Результат приёмки (T-065)
- `dialogue.rs` (новый модуль, `pub mod dialogue;` в `lib.rs`):
  `DIALOGUE_SCHEMA_VERSION=1`, лимиты `MAX_DIALOGUE_NODES=1024`,
  `MAX_DIALOGUE_CHOICES=16`, `MAX_DIALOGUE_LINES=32`,
  `MAX_DIALOGUE_TEXT_CHARS=2048`, `MAX_DIALOGUE_CONDITION_DEPTH=16`,
  `MAX_DIALOGUE_EFFECTS=32`, `MAX_DIALOGUE_VARIABLES/FLAGS/ITEMS=1024`,
  `MAX_DIALOGUE_NAME_CHARS=128`.
- Строгая JSON-схема через `crate::json` (`DialogueGraph::from_json`/
  `to_json`, round-trip, неизвестные поля/типы отклоняются, version!=1 ->
  UnsupportedVersion); граф/узлы (`speaker`, `portrait`, `lines`, `next`,
  `choices`, `on_enter`) + `DialogueChoice` (text/next/condition/effects);
  условия `flag`/`not`/`all`/`any`/`var_compare` (Eq..Ge)/`has_item`;
  эффекты `set_flag`/`set_var`/`add_var`/`give_item`/`take_item`/
  `emit_event`; `DialogueError` (Debug/Clone/PartialEq/Display+Error+
  source) со всеми вариантами, без паник.
- `DialogueState` (BTreeMap flags/vars/items, лимиты, flag/set_flag/var/
  set_var/add_var/item_count/give_item/take_item, Default), `DialogueEvent`,
  `DialogueOutcome`, `DialogueStep { events, outcome }`, `DialogueChoiceView`,
  `DialogueView` (кэшируется), `DialogueSession::new(graph, state)` (start-
  узел, on_enter эффекты/события, кэш view), `advance_page`,
  `select_choice` (проверка last page/индекса/условия; unavailable ->
  ChoiceUnavailable без мутаций), `restart`/`restart_with_state`,
  `view()/state()/graph()/node_id()/is_ended()/is_awaiting_choice()`;
  транзакционные переходы/ошибки, детерминизм (BTreeMap, без времени/
  случайности), события не дублируются при чтении view.
- 52 теста `dialogue::`: JSON round-trip/строгие ошибки/лимиты, все условия
  и эффекты, state/лимиты/rollback, сессия (страницы/выборы/циклы/
  restart/state между диалогами/view/события), детерминизм 100 повторов,
  Display/Error/source; `cargo test --lib dialogue::` — 52 passed;
  `cargo test --lib` — 806 passed; `cargo clippy --lib --tests -- -D
  warnings` — 0; rustfmt ok.
- Риски/замечания: модуль крупный (~5.6k строк с тестами) — при развитии
  UI-виджета/локализации/квестов выделять подмодули; UI-диалог (текст/
  портреты/выбор мышью/клавиатурой) — T-065b/DEMO-003; `DialogueSession`
  владеет графом (клонирование графа на сессию; для многих NPC —
  шарить `Arc`/`Rc` или добавить `new_shared` при необходимости).
Основание: обратная связь владельца по DEMO-003 («маленький проект с
персонажами, диалоговой системой, в стиле изометрической RPG»),
`docs/DEMOS.md`, `docs/ANIMATION_RESEARCH.md` (не-MVP, production-grade),
собственный `json.rs` (T-040/T-041). Зависит от `json.rs` (в main).

## Цель
Новый модуль `3tone/rust/src/dialogue.rs` (+ строка `pub mod dialogue;` в
`lib.rs`; другие файлы не трогать): production-grade data-driven диалоги
для DEMO-003: строгая JSON-схема (версия 1) через собственный `crate::json`,
граф узлов (спикер, страницы текста, варианты ответов, условия/эффекты,
переходы/циклы), детерминированный `DialogueSession` (state machine:
флаги/переменные/предметы, события для игры, проверка условий, применение
эффектов, ветвление, страницы, завершение), кэшированное `DialogueView` для
UI (без аллокаций на каждый кадр), типизированные ошибки/лимиты,
headless-тесты. UI-виджет диалога/портреты/звук — отдельные задачи
(T-065b/DEMO-003), но API отдаёт всё нужное для UI (`DialogueView`:
speaker, page text, choices с available, опционально portrait id).
Никаких сторонних зависимостей/`unsafe`/паник; не-MVP.

## Объём (только `3tone/rust/src/dialogue.rs` новый + `pub mod dialogue;`
в `lib.rs`; другие файлы/docs не трогать)
1. **Лимиты/схема:** `DIALOGUE_SCHEMA_VERSION: u32 = 1`,
   `MAX_DIALOGUE_NODES` (напр. 1024), `MAX_CHOICES_PER_NODE` (напр. 16),
   `MAX_LINES_PER_NODE` (напр. 32), `MAX_TEXT_CHARS` (напр. 2048),
   `MAX_CONDITION_DEPTH` (напр. 16), `MAX_EFFECTS_PER_CHOICE` (напр. 32),
   `MAX_VARIABLES`/`MAX_ITEMS` (напр. 1024). Публичные/документированные.
2. **Данные/JSON (собственный `crate::json` — изучить его API и
   использовать только его; строгий parse/сериализация):**
   - `DialogueScript`/`DialogueGraph` (Clone/Debug/PartialEq):
     `version: u32` (обязательно 1, иначе `UnsupportedVersion`),
     `start: Option<String>` (если None — первый узел в порядке файла? лучше
     требовать явный `start` или fallback на первый; задокументировать),
     `nodes: Vec<DialogueNode>` (или BTreeMap; детерминированный порядок —
     Vec с уникальными `id` или BTreeMap; для JSON round-trip сохранять
     порядок/детерминизм), `metadata`/заголовок опционально.
   - `DialogueNode { id: String, speaker: String (может быть пустым? —
     требовать непустой ≤128), portrait: Option<String>, lines: Vec<String>
     (1..=MAX_LINES_PER_NODE, непустые ≤MAX_TEXT_CHARS, без control-символов?
     разрешить `\n`?), next: Option<String> (для линейного перехода после
     последней страницы, если нет choices), choices: Vec<DialogueChoice>,
     on_enter: Vec<DialogueEffect> (опционально) }`.
   - `DialogueChoice { text: String (1..=MAX_TEXT_CHARS), next: Option<String>
     (None = завершить диалог), condition: Option<DialogueCondition>,
     effects: Vec<DialogueEffect>, once: bool? (опционально, если просто —
     можно без once, но циклы/повторы допустимы) }`.
   - `DialogueCondition` (serde-подобная JSON-схема на своём JSON; теги
     `type` или `kind` — четко задокументировать и поддержать):
     `Flag { name: String, value: bool? }` (или `HasFlag`/`NotFlag`),
     `Not(Box<Condition>)`, `All(Vec<Condition>)`/`Any(Vec<Condition>)`
     (пустой All = true / Any = false — документировать), `VarCompare
     { name, op: Eq/NotEq/Lt/Le/Gt/Ge, value: i64 }` (или f32? — i64 +
     f32 вариант? выбрать i64 для детерминизма или поддержать Int/Float;
     проще `Value::Int(i64)`/`Bool(bool)`/`Float(f32)` с finite-проверкой),
     `HasItem { name, count: u32 }` (>= count, default 1). Глубина
     вложенности ≤ MAX_CONDITION_DEPTH, имена непустые ≤128 без control.
   - `DialogueEffect`: `SetFlag { name, value: bool }`,
     `SetVar { name, value: i64 }`/`AddVar { name, delta: i64 }`,
     `GiveItem { name, count: u32 }`/`TakeItem { name, count: u32 }`,
     `EmitEvent { name: String }` (событие для игры: звук/квест/анимация/
     открыть дверь) — документировать JSON-представление (тег `type`).
   - JSON load/save: `DialogueGraph::from_json(text: &str) ->
     Result<Self, DialogueError>` (строгий: обязательные поля, неизвестные
     поля — ошибка `UnknownField` или игнор? — лучше строго отклонять
     неизвестные поля/типы, чтобы ловить опечатки; документировать),
     `to_json(&self) -> Result<String, DialogueError>` (детерминированный,
     round-trip `from_json(to_json(g)) == g`, schema version 1).
     `DialogueError` (Debug/Clone/PartialEq/Display+Error; варианты:
     `Json(crate::json::JsonError)`/`JsonParse` (если JsonError не Clone —
     адаптировать/типизировать), `UnsupportedVersion(u32)`, `EmptyNodes`,
     `TooManyNodes`, `DuplicateNode(String)`, `InvalidNodeId`/`InvalidText`/
     `InvalidSpeaker`, `MissingStart`/`UnknownStart(String)`,
     `UnknownNext { node, next }`, `TooManyChoices`, `TooManyLines`,
     `InvalidCondition`/`ConditionTooDeep`, `InvalidEffect`, `LimitExceeded`,
     `ChoiceUnavailable`, `InvalidChoiceIndex`, `DialogueEnded`,
     `LengthMismatch`, `NonFiniteValue` и т.п. — без паник).
3. **State/сессия (`DialogueSession`):**
   - `DialogueState` (Clone/Debug/PartialEq): `flags: BTreeMap<String,bool>`,
     `vars: BTreeMap<String,i64>` (или enum Value), `items:
     BTreeMap<String,u32>`; лимиты MAX_VARIABLES/MAX_ITEMS/MAX_FLAGS;
     методы `flag/set_flag/var/set_var/add_var/item_count/give_item/
     take_item` с типизированными ошибками (например, take_item при
     недостатке — ошибка/0, выбрать и документировать); `Default`.
   - `DialogueOutcome` (Clone/Debug/PartialEq): `Continue`,
     `Ended { node: Option<String> }` (или `Finished`), возможно
     `WaitingForChoice`.
   - `DialogueView` (Clone/Debug/PartialEq): `node_id: String`,
     `speaker: String`, `portrait: Option<String>`, `page_index: usize`,
     `page_count: usize`, `text: String` (текущая страница),
     `choices: Vec<DialogueChoiceView { index: usize, text: String,
     available: bool }>`, `is_last_page: bool`; кэшируется в сессии,
     `view(&self) -> Option<&DialogueView>` (без аллокаций на кадр).
   - `DialogueSession`: `start(graph: DialogueGraph, state:
     DialogueState) -> Result<Self, DialogueError>` (или `new(&graph)` с
     клонированием/Arc? — хранить `DialogueGraph` внутри сессии или
     ссылку с lifetime; проще `DialogueSession::new(graph: DialogueGraph,
     initial_state: DialogueState)` — владеет графом; `new_shared` не
     обязателен) — начинает со `start` узла, применяет `on_enter`
     эффекты (и их события), кэширует view; `advance_page(&mut self) ->
     Result<DialogueStep, DialogueError>`: если есть choices на последней
     странице — ожидание выбора (`awaiting_choice`), иначе следующая
     страница; после последней страницы: если choices — ждать; иначе
     `next` -> переход (эффекты on_enter, страница 0), или `None` ->
     Ended; `select_choice(&mut self, index: usize) -> Result<DialogueStep,
     DialogueError>`: только на последней странице/при choices (иначе
     ошибка), проверить condition; unavailable -> `ChoiceUnavailable`;
     применить effects (последовательно, детерминированно), затем
     `next` -> переход/Ended; `DialogueStep` { view: Option<DialogueView>
     или копия? — возвращать `Vec<DialogueEvent>`/флаги? Лучше `events`:
     Vec<DialogueEvent> в шаге (аллокация только на действие игрока, не
     на кадр) + `outcome: DialogueOutcome`; `view()` читает
     кэш; `events` — `Vec<DialogueEvent>` с именами/эффектами? Определить
     `DialogueEvent { name: String }`/или enum для EmitEvent; события
     из on_enter/effects возвращаются в шаге, НЕ дублируются при
     повторном чтении; `state(&self) -> &DialogueState`;
     `node_id()`/`is_ended()`/`is_awaiting_choice()`;
     `restart()` (сброс к start, состояние сохраняется или
     сбрасывается? — документировать; `restart_with_state`).
   - **Детерминизм:** одинаковые graph/state/действия -> бит-в-бит
     одинаковые state/view/events; никаких HashMap (BTreeMap), времени,
     случайности; ошибки не оставляют частичных мутаций состояния
     (например, `select_choice` с недоступным выбором не меняет state,
     или применяет эффекты транзакционно: подготовить новый state,
     применить, закоммитить; документировать).
4. **Оформление/проверки:** doc-комментарии на английском (JSON-схема с
   примерами для всех узлов/условий/эффектов, семантика страниц/выбора/
   условий/эффектов/событий, лимиты, ошибки, детерминизм, транзакционность,
   не-MVP: лимиты расширяемы). MSRV 1.70, zero-deps, без `unsafe`/
   `#[allow]`/`unwrap()`/`expect()`/`panic!`/`TODO` в библиотечной части
   (в тестах `unwrap` можно). Тесты `#[cfg(test)]`:
   - JSON: пример скрипта со всеми типами условий/эффектов/узлов ->
     `from_json`/`to_json` round-trip; строгие ошибки (неизвестные поля/
     типы, битый JSON, version!=1, пустые nodes, duplicate id, unknown
     start/next, пустые/длинные/control строки, >лимитов, conditions
     depth/unknown op, effects >лимита); Display/Error/source;
   - условия: все варианты (flag true/false, not, all/any включая пустые,
     var compare все op, has_item >=count, вложенность/глубина);
   - эффекты/state: set_flag/set_var/add_var/give/take (включая
     недостаток предметов), emit events; порядок применения; rollback при
     ошибке; лимиты переменных/предметов;
   - сессия: линейный диалог с pages -> advance_page до End; выборы:
     available/unavailable, select_choice (применение effects, переход,
     End при next=None), выбор не на последней странице/вне диапазона ->
     ошибка без мутаций; on_enter эффекты/события; циклы/возвраты;
     restart; кэшированный view (ссылка не меняется без действий? по
     возможности); events не дублируются при повторном чтении view;
     состояние сохраняется между диалогами (флаги/предметы);
   - детерминизм: два запуска одинакового сценария с одинаковыми
     действиями -> одинаковые state/view/events бит-в-бит; 100 итераций;
   - `cargo test --lib dialogue::`, `cargo test --lib` (754+), `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` (0 ошибок), rustfmt
     `rust/src/dialogue.rs rust/src/lib.rs`. Полные гейты не запускай;
     commit не делай; отчёт по Agents.md.

## Признаки игрушечной реализации (не принимать)
- Заглушки/`TODO`/`unwrap()`/`expect()`/`panic!`/`unsafe`/`#[allow]`/
  новые зависимости/правки вне `dialogue.rs`/`lib.rs`.
- Свой JSON-парсер строк вместо `crate::json`; HashMap/время/случайность в
  state machine; отсутствие валидации схемы/ссылок/условий/лимитов (паника
  на unknown node/next/choice); частичные мутации при ошибке; события
  теряются/дублируются; условия не проверяются или фильтруют choices
  скрытием без `available`; нет страниц/циклов/round-trip; тесты только на
  happy path.

## Не-цели
- UI-виджет диалога/портреты/текстовый ввод (T-065b/DEMO-003), озвучка/
  звук (T-060/демо), квесты/инвентарь как игровые системы (эффекты/флаги
  достаточны для DEMO-003), локализация/переводы, сохранение в JSON
  состояния сессии (при необходимости отдельно), граф узлов редактора.
