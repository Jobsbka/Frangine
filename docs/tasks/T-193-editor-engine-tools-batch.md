# T-193..T-199 — ударная партия 01.01.2027: редактор, движок, инструменты

Общие правила (Agents.md обязателен):

- zero-deps, `std`-only; MSRV 1.70, edition 2021;
- safe Rust, `unsafe` только в `platform_*.rs` (в этих задачах не нужен);
- production-код без `unwrap()`/`expect()`/`panic!`/`todo!`/`unimplemented!`/
  `TODO`/`FIXME`/новых `#[allow]`/production-заглушек/fake-success;
- публичные ошибки — typed enum + `Display` + `Error` (русские сообщения в
  стиле модуля); doc-комментарии на английском;
- NaN/Inf/переполнения/лимиты/индексы валидируются на границе; ошибочные
  пути не оставляют частичных мутаций;
- детерминизм (стабильный порядок, BTreeMap/BTreeSet, никаких time/thread-
  зависимых assert); benchmark-смоук — hash/fold без `Instant`;
- не ломать существующий публичный API и существующие тесты;
- субагент НЕ коммитит, НЕ пушит, НЕ трогает чужие/untracked файлы, НЕ
  откатывает изменения; проверки только локальные:
  `cargo test --lib <module>::` или `cargo test --example editor`,
  `cargo check`, `rustfmt --edition 2021 <свои файлы>`;
- отчёт по формату Agents.md (получено/возвращено GMT+3, фактически
  запущенные команды и результаты, риски/ограничения).

## T-193 — EDITOR-004b/005b: Rigging + CommandHistory в UI редактора (paid DeepSeek)

Файлы: только `3tone/examples/editor/*.rs` (без `3tone/rust/src/*`, без docs).
`T-124` добавил headless `rigging.rs`, `T-180` — `command_history.rs`, но оба
не подключены к UI/инспектору и закрыты `#![allow(dead_code)]`; в `model.rs`
есть модульные `#[allow(dead_code)]` для rigging/tooling/batch API.

Сделать production-интеграцию:
1. Панель/режим Rigging в редакторе: выбор скелета/сустава в иерархии
   (skeleton/rest/bind/лимиты), назначение/покраска весов (assign/paint/
   normalize/max influences), валидация, превью скиннинга на реальном
   `SkeletonAsset`/`MeshAsset` (загрузка из native/asset или синтетический
   детерминированный скелет/меш), русские подписи/ошибки/подсказки, горячие
   клавиши/команды.
2. Реальное использование `CommandHistory`/batch/snapshot API в UI-операциях
   (undo/redo/batch/cancel, Ctrl+Z/Ctrl+Y/Ctrl+Shift+Z) для mesh/rigging/
   location/правок; убрать `#![allow(dead_code)]` и модульные allow там, где
   API реально подключён; оставшиеся allow допустимы только с обоснованием и
   не для публичных инструментов.
3. Тесты редактора: успех/отказ/границы/детерминизм/undo-redo-атомарность/
   отсутствие регрессий существующих 70 тестов; русская локализация.
4. Проверки: `cargo test --example editor`, `cargo test --lib` (если нужен
   контроль общих изменений), `rustfmt --edition 2021` по своим файлам;
   максимум 1 платный слот (этот).

## T-194 — REND-011: shader_dsl production-hardening (free `cheapseek/beam-contributor`)

Файл: только `3tone/rust/src/shader_dsl.rs` (`lib.rs` не трогать — модуль уже
подключён).
Провести production-аудит и развитие DSL/компилятора шейдеров: полнота
лексеров/парсера/типов/выражений/statements/объявлений/функций/структур,
корректная генерация GLSL 120/330, диагностика с позициями, лимиты размера/
токенов/вложенности/объявлений, запрет NaN/неизвестных типов/дублей,
отсутствие паник/переполнений на границах, детерминизм; совместимость с
`shader.rs` (только чтение; проверка валидности выхода через существующие
API, где возможно); тесты успеха/отказов/границ/регрессий и детерминированный
бенчмарк-смоук; production unwrap/expect/panic/TODO = 0.
Проверки: `cargo test --lib shader_dsl::`, `cargo check`,
`rustfmt --edition 2021 rust/src/shader_dsl.rs`.

## T-195 — T-083b: LOD/QEM production-hardening (free `cheapseek/iceman-contributor-free`)

Файл: только `3tone/rust/src/lod.rs`.
Аудит/развитие детерминированной QEM-симплификации: сохранение/явный отказ
атрибутов (нормали/UV/скиннинг/материалы), границы/вырожденные/битые меши,
NaN/Inf/индексы/переполнения, лимиты целей/уровней/дистанций, typed
`LodError`, `LodChain`/`from_targets`/`with_distances`/`select`, метрики
ошибки/чисел, детерминизм и стабильный порядок, тесты успеха/отказов/границ/
регрессий + benchmark-смоук; не ломать API/старые тесты.
Проверки: `cargo test --lib lod::`, `cargo check`,
`rustfmt --edition 2021 rust/src/lod.rs`.

## T-196 — TOOL-002: CLI `inspect-native`/`inspect-scene` + отчёты (free `opencode/deepseek-v4.1-flash-free`)

Файлы: только `3tone/rust/src/main.rs`, `3tone/rust/src/asset_lint.rs`.
Добавить детерминированные CLI-команды инспекции:
- `inspect-native <asset.json> [--json]` — сводка native asset (schema/версия,
  меши/вершины/треугольники, скелет/суставы, skin/веса, анимации/клипы/кадры,
  материалы, лимиты/ошибки);
- `inspect-scene <scene.native.json> [--json]` — сводка native scene
  (schema/версия, объекты/слои/коллайдеры/триггеры/якоря/материалы,
  валидационные ошибки/предупреждения).
Оформление: `--help` и сообщения на русском, коды выхода 0/valid, 1/invalid
или ошибка, 2/usage (согласовать с существующими `validate-scene`/`lint-native`),
`--json` — строгий детерминированный JSON через `json.rs`; лимиты размеров/
входов, typed ошибки, без паник/unwrap в production; тесты CLI успеха,
отказов, границ, `--help`, JSON-стабильности; не ломать существующие команды/
тесты `main.rs`/`asset_lint.rs`.
Проверки: `cargo test --lib asset_lint::`, `cargo test --bins`,
`cargo check`, `rustfmt --edition 2021 rust/src/main.rs rust/src/asset_lint.rs`.

## T-197 — EDITOR-003c: mesh_edit production audit/limits/benchmark (free `opencode/iceman-free`)

Файл: только `3tone/rust/src/mesh_edit.rs`.
Аудит/усиление всех операций `EditableMesh`: extrude/inset/bevel/loop-cut/
split/weld/merge/normals/UV/seams/snap/material/transform/selection/topology
report; транзакционность и rollback при ошибках, NaN/Inf/переполнения,
лимиты рёбер/граней/вершин/итераций, детерминизм порядка, устойчивость к
вырожденным/не-манифолд/смешанным граням, round-trip `MeshAsset`, тесты
успеха/отказов/границ/регрессий + benchmark-смоук без времени; не ломать API/
61 существующий тест, production unwrap/expect/panic/TODO = 0.
Проверки: `cargo test --lib mesh_edit::`, `cargo check`,
`rustfmt --edition 2021 rust/src/mesh_edit.rs`.

## T-198 — TOOL-003: baking pipeline production audit (free `opencode/mimo-v2.6-flash-free`)

Файл: только `3tone/rust/src/baking.rs`.
Аудит/усиление детерминированного bake-пайплайна: строгая валидация конфига
(версия/поля/лимиты/NaN/дубли/пути/выход за пределы каталога), разрешение
зависимостей/ассетов и ошибки, атомарность/cleanup при отказе (не оставлять
битый выход/временные файлы), детерминированный порядок и отчёт, 3PAK+LZ
интеграция без регрессий, typed ошибки, тесты успеха/отказов/границ/
детерминизма + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: `cargo test --lib baking::`, `cargo check`,
`rustfmt --edition 2021 rust/src/baking.rs`.

## T-199 — T-140b: graph DSL production audit (free `opencode/crux-alpha-free`)

Файл: только `3tone/rust/src/dsl.rs`.
Аудит/развитие DSL/скриптового слоя графов: лексер/парсер/исполнитель,
лимиты размера/токенов/вложенности/переменных/узлов, NaN/Inf/переполнения,
typed ошибки с позициями, детерминизм и стабильный порядок, транзакционность
при ошибках, отсутствие паник/unwrap/TODO, совместимость с `core::Graph`/
`execution.rs` (только чтение), тесты успеха/отказов/границ/регрессий +
benchmark-смоук; не ломать публичный API/старые тесты.
Проверки: `cargo test --lib dsl::`, `cargo check`,
`rustfmt --edition 2021 rust/src/dsl.rs`.

## T-200 — ANIM-086: animation_controller production-hardening (free `opencode/flint-v1.1-free`)

Файл: только `3tone/rust/src/animation_controller.rs`.
Аудит/развитие: слои/маски/веса/NLA/sync groups/state transitions/crossfade/
root motion/события/сокеты/циклы; валидация NaN/Inf/лимиты/переполнения,
typed ошибки, транзакционность при отказах, детерминизм порядка, отсутствие
паник/unwrap/TODO в production; совместимость с существующим API/32 тестами;
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени.
Проверки: `cargo test --lib animation_controller::`, `cargo check`,
`rustfmt --edition 2021 rust/src/animation_controller.rs`.

## T-201 — SCENE-003: native_scene production-hardening (free `opencode/hy4-flash-free`)

Файл: только `3tone/rust/src/native_scene.rs`.
Аудит/развитие: строгая версия/схема JSON, лимиты размеров/объектов/ссылок,
NaN/Inf/дубли ID/циклы/пути/якоря/слои/коллайдеры/материалы, транзакционность,
детерминизм порядка и сериализации, typed ошибки, отсутствие паник/unwrap/
TODO; не ломать `examples/editor/locations/*.native.json` и существующие
9 тестов; тесты успеха/отказов/границ/round-trip + benchmark-смоук.
Проверки: `cargo test --lib native_scene::`, `cargo check`,
`rustfmt --edition 2021 rust/src/native_scene.rs`.

## T-202 — SKEL-002: skeleton production-hardening (free `opencode/nemotron-3.5-super-vl-free`)

Файл: только `3tone/rust/src/skeleton.rs`.
Аудит/развитие: иерархия/rest/bind/лимиты/pose/пространственные конверсии,
циклы/дубли/NaN/Inf/переполнения/пустые кости/индексы, typed ошибки,
детерминизм, JSON round-trip при наличии, тесты успеха/отказов/границ/
регрессий + benchmark-смоук; совместимость с skinning/animation (только
чтение); production unwrap/expect/panic/TODO = 0.
Проверки: `cargo test --lib skeleton::`, `cargo check`,
`rustfmt --edition 2021 rust/src/skeleton.rs`.

## T-203 — EXEC-002: runtime/executor production-hardening (free `opencode/nemotron-3.5-lightning-free`)

Файл: только `3tone/rust/src/runtime.rs`.
Аудит/развитие: Value JSON/конверсии, Executor/Graph/run/run_parallel/run_to,
лимиты узлов/значений/глубины/времени/порогов, NaN/Inf/переполнения,
typed `ExecutionError`, детерминизм порядка, транзакционность/отмена без
частичных мутаций, отсутствие паник/unwrap/TODO; совместимость с `factory.rs`/
`nodes.rs`/`execution.rs` (только чтение); тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени.
Проверки: `cargo test --lib runtime::`, `cargo check`,
`rustfmt --edition 2021 rust/src/runtime.rs`.

## T-204 — UI-065: ui_immediate production-hardening (free `opencode/muse-ember-1.1-free`)

Файл: только `3tone/rust/src/ui_immediate.rs`.
Аудит/развитие: Context/Ui/Memory, виджеты/фокус/клики/drag/клавиатура,
clip/hit-test/координаты/масштаб DPI, NaN/Inf/переполнения/лимиты, typed
ошибки/детерминизм, отсутствие паник/unwrap/TODO; не ломать API/24 теста;
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени.
Проверки: `cargo test --lib ui_immediate::`, `cargo check`,
`rustfmt --edition 2021 rust/src/ui_immediate.rs`.

## T-205 — PLUG-002: plugin API production-hardening (free `opencode/big-pickle`)

Файл: только `3tone/rust/src/plugin.rs`.
Аудит/развитие: Version/манифест/зависимости/version constraints/extension
points/handlers/registry/resolve_load_order, циклы/конфликты/лимиты/NaN/
переполнения/дубли, строгий JSON round-trip, typed ошибки, детерминизм,
отсутствие паник/unwrap/TODO; не ломать API/5 тестов; тесты успеха/отказов/
границ/регрессий + benchmark-смоук без времени.
Проверки: `cargo test --lib plugin::`, `cargo check`,
`rustfmt --edition 2021 rust/src/plugin.rs`.

## T-206 — AUDIT-002: read-only ревью NET-003/004 (free `gemini/gemini-3.5-flash-lite`)

Файлы: только чтение (`3tone/rust/src/net.rs`, `net_sim.rs`,
`docs/tasks/T-111-parallel-engine-batch.md` T-120/T-128). НЕ редактировать
код/доки, не коммитить. Провести независимый production-аудит: протокол
версия/лимиты/валидация, host-авторитетная репликация world/mechanisms/runes/
lever/gate/portal/latch/health/animation/coop actions/events/ack/reconnect/
desync, lobby/session/loopback/net_sim задержки/потери/джиттер/дубликаты,
детерминизм, паники/unwrap/TODO в production, покрытие тестами. Вернуть
структурированный отчёт: что проверено, найденные дефекты с файлами/строками
и приоритетом, чего не хватает для приёмки T-120/T-128.

## T-207 — AUDIT-003: read-only ревью платформы/X11-паритета (free `zai/glm-4.7-flash`)

Файлы: только чтение (`3tone/rust/src/platform_win32.rs`, `platform_gl.rs`,
`platform_x11.rs`, `platform_time.rs`, `platform_alsa.rs`, `platform_net.rs`,
`docs/tasks/T-111-parallel-engine-batch.md` T-183/T-188/T-191). НЕ
редактировать, не коммитить. Проверить симметрию Win32/X11 API, fullscreen/
framebuffer_size/skinned vertices, высокоточные таймеры/sleep, RAII/утечки,
unsafe-инварианты и типизированные ошибки, что реально не компилируется на
Windows/Linux; отчёт с дефектами (файл:строка, приоритет) и списком рисков
для следующих смен.

## T-208 — ASSET-003: native_asset production-hardening (free `groq/gpt-oss-120b`)

Файл: только `3tone/rust/src/native_asset.rs`.
Аудит/развитие строгого native asset кодека v1: mesh/skeleton/skin/animation/
materials JSON/бинарные конверсии, лимиты/NaN/Inf/индексы/дубли/версии,
round-trip, транзакционность, typed ошибки, детерминизм, отсутствие паник/
unwrap/TODO; не ломать API/17 тестов; тесты успеха/отказов/границ/регрессий
+ benchmark-смоук без времени.
Проверки: `cargo test --lib native_asset::`, `cargo check`,
`rustfmt --edition 2021 rust/src/native_asset.rs`.
