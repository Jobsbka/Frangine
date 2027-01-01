# T-294a — STORY-001: движковое ядро сценария (ScenarioDocument) (free `opencode/iceman-free`)

Причина: `docs/CJM_PRODUCT_GAPS.md` §2/§4: для сценариста нужен не только
диалог, а полноценный документ сценария (главы/сцены/цели/переменные/
диалоги/заметки/привязка к локации), поверх существующего `dialogue.rs`
(`DialogueGraph`, условия/эффекты/валидация/state machine). T-294a —
движковый фундамент; T-294b — OGON-сериализация/CLI; T-294c — Story IDE UI.

## Ограничения
- Файлы (только они): новый `3tone/rust/src/scenario.rs`,
  `3tone/rust/src/lib.rs` (только `pub mod scenario;` + doc-строка).
  Без main.rs/examples/прочих rust/src/docs/git. Другие агенты правят
  ga_backend/registry, editor, audio, render, mesh/fbx — не пересекается.
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. **Модель** (`scenario.rs`, публичные типы с doc-комментариями):
   - `SCENARIO_SCHEMA_VERSION = 1`; лимиты (generous, safety):
     MAX_CHAPTERS=256, MAX_SCENES=4096, MAX_OBJECTIVES_PER_SCENE=128,
     MAX_DIALOGUES_PER_SCENE=64, MAX_VARIABLES=4096,
     MAX_SCENARIO_TEXT_CHARS=8192, MAX_NAME_CHARS=128;
   - `LocalizedText { ru: String, en: String }` (методы `new`, `is_empty`,
     `validate`: не NUL, лимит символов, хотя бы одно поле непустое? —
     задокументировать; для заголовков/целей);
   - `ScenarioValue { Bool(bool), Int(i64), Text(String) }` (Text с лимитом),
     `ScenarioVariable { kind: ScenarioVariableKind { Bool, Int, Text },
     initial: ScenarioValue, description: Option<String> }` — validate:
     initial соответствует kind, имя-идентификатор валидно;
   - `ScenarioObjective { id, text: LocalizedText, condition:
     Option<DialogueCondition>, effects: Vec<DialogueEffect> }` (переиспользовать
     типы `crate::dialogue` для условий/эффектов; сериализация/OGON —
     T-294b);
   - `ScenarioDialogue { id: String, title: Option<LocalizedText>,
     graph: DialogueGraph }` — `DialogueGraph` из `crate::dialogue`
     (валидируется `graph.validate()`);
   - `ScenarioScene { id, title: LocalizedText, summary: Option<String>,
     location: Option<String> (id локации/объекта), objectives:
     Vec<ScenarioObjective>, dialogues: Vec<ScenarioDialogue>,
     notes: Option<String> }`;
   - `ScenarioChapter { id, title: LocalizedText, summary: Option<String>,
     scenes: Vec<String> }`;
   - `ScenarioDocument { version: u32, title: LocalizedText, author:
     Option<String>, description: Option<String>, chapters:
     Vec<ScenarioChapter>, scenes: BTreeMap<String, ScenarioScene>,
     variables: BTreeMap<String, ScenarioVariable>, start_scene:
     Option<String> }` (детерминированный порядок: главы в порядке
     документа, сцены/переменные в BTreeMap).
2. **Валидация/запросы**:
   - `ScenarioError` (Clone, Debug, PartialEq, `Display` русский +
     `std::error::Error`), typed ошибки: unsupported version/empty/limits/
     invalid id/duplicate chapter/scene/objective/dialogue/unknown scene
     reference/duplicate scene in chapter/start scene missing or unknown/
     invalid dialogue (обёртка `DialogueError`)/variable kind mismatch/
     NUL/too long/non-finite (где применимо);
   - `ScenarioDocument::validate(&self) -> Result<(), ScenarioError>`:
     транзакционная read-only проверка всех инвариантов; уникальные id
     глав/сцен/диалогов/целей; все ссылки глав на сцены существуют; каждая
     сцена принадлежит хотя бы одной главе? (или задокументировать —
     лучше требовать: все сцены перечислены в главах ровно один раз, либо
     разрешить не привязанные с предупреждением; выбери и протестируй);
     `start_scene` валиден, если `Some` (и не пуст); диалоги проходят
     `DialogueGraph::validate()`; цели/диалоги уникальны в сцене;
     лимиты/длины/идентификаторы (`[A-Za-z0-9_.-]`, не пусто);
   - запросы: `scene(&self, id) -> Option<&ScenarioScene>`,
     `scene_ids_in_order() -> Vec<&str>` (по главам/сценам),
     `dialogue(scene_id, dialogue_id) -> Option<&DialogueGraph>`,
     `variable(name) -> Option<&ScenarioVariable>`,
     `unreachable_scenes() -> Vec<String>` (идти от start_scene по главам?
     сцены не имеют переходов; можно определить `next_scenes` поле? —
     проще: не добавлять, а `validate()` проверяет покрытие главами и
     `start_scene`; если хочешь переходы — добавь
     `next: Vec<String>` в Scene и проверяй ссылки/достижимость BFS;
     выбери и задокументируй; главное — production-полезная модель с
     ветвлением сцен);
   - `ScenarioBuilder` или удобные конструкторы? Не обязательно; главное —
     публичные поля/API, документированные контракты.
3. **Тесты (детерминированные, без `Instant`)**:
   - сборка валидного сценария (2 главы, 3 сцены, цели, 2 диалога с
     `DialogueGraph::from_json` или ручной сборкой, переменные Bool/Int/
     Text) → validate ok; запросы возвращают корректные сцены/диалоги/
     переменные в детерминированном порядке; повторный validate
     идемпотентен;
   - отказы: unsupported version, пустой title/id, дубликаты id глав/сцен/
     целей/диалогов, unknown scene reference, сцена не в главе/дважды,
     отсутствующий/неизвестный start_scene, невалидный DialogueGraph
     (пробросить typed), variable kind mismatch, NUL/слишком длинный
     текст/имя, превышение лимитов (chapters/scenes/objectives/dialogues/
     variables — без гигантских строк, где возможно проверить лимит
     валидацией/генерацией разумного размера; для больших лимитов можно
     проверить константы/границы);
   - детерминизм: два одинаковых сценария дают одинаковый порядок
     запросов/ошибок; benchmark-smoke без `Instant`.
4. **Проверки**: `cargo test --lib scenario::`, `cargo test --lib
   dialogue::`, `cargo check`, `cargo clippy --all-targets -- -D warnings`
   (0 ошибок в ваших файлах; внешние игнорируй/сообщи; параллельно другие
   агенты правят иные модули), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без
   мусора/отчётов в repo.

## T-294b — STORY-002: OGON-сериализация `ScenarioDocument` (free `cheapseek/iceman-contributor-free`)

Файл (только он): `3tone/rust/src/scenario.rs` (без lib.rs/main/examples/
прочих файлов/docs/git; модуль уже объявлен в lib.rs, T-304a может править
lib.rs — не трогать).

Добавить аддитивно:
- `ScenarioDocument::to_ogon_string(&self)` / `from_ogon_str(text: &str)` и
  `to_ogon`/`from_ogon` (если удобно) через `crate::ogon` (без JSON-строк
  внутри `.ogon`, без второго парсера): метаданные `#!ogon version 1.0`
  + `format "3tone.scenario"` + `schema`/`version`; представить ВЕСЬ
  документ: title/author/description, variables (kind/initial/description),
  chapters (id/title/summary/scenes), scenes (id/title/summary/location/
  objectives с DialogueCondition/DialogueEffect/notes/next_scenes),
  dialogues (`DialogueGraph`: start/title/nodes/speaker/portrait/lines/
  next/choices/on_enter/conditions/effects) — все поля без потери
  семантики, детерминированный канонический порядок.
  * Допустимо: узлы `@Scenario`/`@Chapter`/`@Scene`/`@Dialogue` с
    атрибутами/ссылками или структурированными OGON-значениями
    (Object/Array/Ref/Base64/String/Int/Float/Bool/Null) — главное
    валидный OGON, без JSON-в-строке и без потери данных.
  * Импорт: строгая валидация метаданных/схемы/типов/дубликатов/лимитов/
    NUL/неизвестных полей/битых ссылок/диапазонов; собрать документ,
    вызвать `ScenarioDocument::validate()`; при ошибке — typed
    `ScenarioError` (расширить аддитивно или обернуть, RU `Display`),
    без частичных мутаций.
  * Round-trip `ScenarioDocument -> OGON -> ScenarioDocument` равен
    исходному (по PartialEq или сравнению полей), устойчивость к порядку
    узлов/пробелам, отказы на битых входах, детерминизм (два экспорта
    побайтово равны), benchmark-smoke без `Instant`.
- Тесты: полный фикстур-сценарий с диалогами (условия/эффекты/выборы/
  несколько строк), переменные Bool/Int/Text, главы/сцены/цели/next_scenes/
  notes; roundtrip + детерминизм; битые/неполные/неизвестные поля/версия/
  дубликаты/JSON-заголовок типа в .ogon; лимиты; существующие 14+ тестов
  scenario и 88 dialogue не ломать.
- Проверки: `cargo test --lib scenario::`, `dialogue::`, `cargo check`,
  `cargo clippy --all-targets -- -D warnings` (0 ошибок в scenario.rs;
  внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
  --all-targets`, `cargo doc --no-deps`, rustfmt. Production без
  unwrap/expect/panic/TODO/new allow/unsafe; отчёт по Agents.md.
