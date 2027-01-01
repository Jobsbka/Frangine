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


## T-209 — NET-005: закрыть low-замечания T-206 и добавить тесты (free gemini/gemini-3.5-flash-lite)

Файлы: только 3tone/rust/src/net.rs, 3tone/rust/src/net_sim.rs.
По отчёту T-206: (1) явно валидировать уникальность/порядок mechanism id в
`apply_mechanism` (без молчаливых дублей; typed NetError); (2) проверить/
задокументировать расширение арены при colliders или закрыть рассинхрон
границ; (3) добавить детерминированные тесты на сильную потерю пакетов
(loss > 50%) + reconcile/hard snap и полный цикл ResyncRequest при
несовпадении state_hash через InMemoryNetwork; (4) seed=0 оставить
запрещённым с понятной ошибкой (проверить сообщение). Не ломать API/тесты;
production no unwrap/expect/panic/TODO/new allow. Проверки:
cargo test --lib net::, cargo test --lib net_sim::, cargo check,

ustfmt --edition 2021 rust/src/net.rs rust/src/net_sim.rs.


## T-210 — SKIN-003: skinning production-hardening (paid DeepSeek)

Файл: только 3tone/rust/src/skinning.rs.
Аудит/развитие CPU PGA-LBS/DQS скиннинга: top-4/веса/нормали/касательные/
zero-weight fallback, NaN/Inf/переполнения/лимиты влияний/костей/вершин,
typed SkinningError, детерминизм, совместимость с GPU palette/сценами
(только чтение), тесты успеха/отказов/границ/регрессий + benchmark-смоук без
времени; не ломать API/22 теста, production unwrap/expect/panic/TODO = 0.
Проверки: cargo test --lib skinning::, cargo check,

ustfmt --edition 2021 rust/src/skinning.rs.

## T-211 — UI-066: ui_core production-hardening (free cheapseek/beam-contributor)

Файл: только 3tone/rust/src/ui_core.rs.
Аудит/развитие UI-ядра редактора/игры: UiInput/UiId/UiMemory/темы/DrawList/
UiBatch/SideEffects/input routing/clip-стек/focus/DPI/overlay, NaN/Inf/
переполнения/лимиты, typed ошибки, детерминизм, отсутствие паник/unwrap/
TODO; не ломать API/32 теста; тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени.
Проверки: cargo test --lib ui_core::, cargo check,

ustfmt --edition 2021 rust/src/ui_core.rs.

## T-212 — SHADER-002: shader.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/shader.rs.
Аудит/развитие GLSL-слоя: парсер/рефлексия/валидация/библиотека/лимиты
размеров/токенов/юниформов/атрибутов/сэмплеров, типы/ошибки с позициями,
typed ошибки, детерминизм, совместимость с platform_gl/shader_dsl/material
(только чтение), тесты успеха/отказов/границ/регрессий + benchmark-смоук без
времени; production unwrap/expect/panic/TODO = 0.
Проверки: cargo test --lib shader::, cargo check,

ustfmt --edition 2021 rust/src/shader.rs.

## T-213 — ANIM-087: animation.rs production-hardening (free opencode/deepseek-v4.1-flash-free)

Файл: только 3tone/rust/src/animation.rs.
Аудит/развитие AnimationClip/треков/ключей/сэмплера (step/linear/slerp/nlerp),
loop modes, AnimationPlayer, cursor cache, NaN/Inf/дубли/лимиты/время/скорость,
typed ошибки, детерминизм, JSON round-trip при наличии, тесты успеха/отказов/
границ/регрессий + benchmark-смоук без времени; production unwrap/expect/
panic/TODO = 0.
Проверки: cargo test --lib animation::, cargo check,

ustfmt --edition 2021 rust/src/animation.rs.

## T-214 — UI-067: ui_hud production-hardening (free opencode/iceman-free)

Файл: только 3tone/rust/src/ui_hud.rs.
Аудит/развитие retained HUD: дерево/ECS, anchors/flex/grid, стили, текст/
картинки, состояния/биндинги, hit-test, JSON/лимиты/NaN/Inf/переполнения,
typed ошибки, детерминизм, тесты успеха/отказов/границ/регрессий + benchmark-
смоук; production unwrap/expect/panic/TODO = 0.
Проверки: cargo test --lib ui_hud::, cargo check,

ustfmt --edition 2021 rust/src/ui_hud.rs.

## T-215 — TOOL-004: pack.rs production-hardening (free opencode/hy4-flash-free)

Файл: только 3tone/rust/src/pack.rs.
Аудит/развитие 3PAK: версии/флаги/CRC/лимиты/пути/дубли/сортировка/атомарность
записи/чтения, защита от переполнений/бомб, LZ-интеграция (только чтение
compress), typed ошибки, детерминизм, round-trip/отказы, тесты и benchmark-
смоук без времени; не ломать API/тесты.
Проверки: cargo test --lib pack::, cargo check,

ustfmt --edition 2021 rust/src/pack.rs.

## T-216 — FBX-004: fbx.rs production-hardening (free opencode/nemotron-3.5-super-vl-free)

Файл: только 3tone/rust/src/fbx.rs.
Аудит/развитие бинарного/ASCII FBX импортёра: память/лимиты/переполнения/
индексы/NaN/Inf/вложенность/узлы/связи/скиннинг/анимации, typed ошибки,
детерминизм, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты
(тяжёлые ignored-тесты сохранить).
Проверки: cargo test --lib fbx::, cargo check,

ustfmt --edition 2021 rust/src/fbx.rs.

## T-217 — UI-068: ui_render production-hardening (free opencode/muse-ember-1.1-free)

Файл: только 3tone/rust/src/ui_render.rs.
Аудит/развитие UI batch/software renderer/GL-границы: scissor/clip/atlas/
blending/DPI/NaN/Inf/переполнения/лимиты вершин/индексов/батчей, typed
ошибки, детерминизм, тесты успеха/отказов/границ/регрессий + benchmark-смоук
без времени; production unwrap/expect/panic/TODO = 0.
Проверки: cargo test --lib ui_render::, cargo check,

ustfmt --edition 2021 rust/src/ui_render.rs.

## T-218 — IMAGE-004: image.rs production-hardening (free opencode/big-pickle)

Файл: только 3tone/rust/src/image.rs.
Аудит/развитие PNG/BMP/TGA декодера/экспортёра: лимиты размеров/памяти/
чанков/глубин/палитр/сжатия, защита от бомб/переполнений/битых CRC,
typed ошибки, детерминизм, round-trip/отказы, benchmark-смоук без времени;
production unwrap/expect/panic/TODO = 0; не ломать API/тесты.
Проверки: cargo test --lib image::, cargo check,

ustfmt --edition 2021 rust/src/image.rs.


## T-219 — CHAR-002: character_controller production-hardening (free zai/glm-4.7-flash)

Файл: только 3tone/rust/src/character_controller.rs.
Аудит/развитие kinematic controller: пресеты Knight/Kitten/Custom, гравитация/
прыжки/coyote/jump buffer, sweep+slide/step-up/slope/потолок/приземление/ledge
probe/PlatformMotion/субшаги, NaN/Inf/переполнения/лимиты, typed ошибки,
детерминизм, отсутствие паник/unwrap/TODO; не ломать API/тесты; тесты успеха/
отказов/границ/регрессий + benchmark-смоук без времени.
Проверки: cargo test --lib character_controller::, cargo check,

ustfmt --edition 2021 rust/src/character_controller.rs.

## T-220 — ENV-002: environment_kit production-hardening (free opencode/nemotron-3.5-lightning-free)

Файл: только 3tone/rust/src/environment_kit.rs.
Аудит/развитие artbook environment kit: модули/семейства/детерминированная
генерация мешей/текстур/вариантов/якорей/материалов/лимиты/NaN/Inf/переполнения/
дубли, typed ошибки, детерминизм и стабильный порядок, round-trip/валидация
native-сцены (совместимость с
ative_scene.rs/examples/editor только
чтение), тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени.
Проверки: cargo test --lib environment_kit::, cargo check,

ustfmt --edition 2021 rust/src/environment_kit.rs.


## T-223 — UI-069: ui_node_editor production-hardening (free opencode/nemotron-3.5-lightning-free)

Файл: только 3tone/rust/src/ui_node_editor.rs.
Аудит/развитие node editor: pan/zoom, ноды/связи, hit-test, drag/selection/
marquee/minimap, лимиты узлов/связей/масштаба, NaN/Inf/переполнения, typed
ошибки, детерминизм, отсутствие паник/unwrap/TODO, тесты успеха/отказов/
границ/регрессий + benchmark-смоук без времени; не ломать API/24 теста.
Проверки: cargo test --lib ui_node_editor::, cargo check,

ustfmt --edition 2021 rust/src/ui_node_editor.rs.


## T-224 — UI-070: ui_dock production-hardening (free opencode/iceman-free)

Файл: только 3tone/rust/src/ui_dock.rs.
Аудит/развитие dock-менеджера редактора: split-дерево, PanelId, tabs,
floating, drag/resize/close, JSON persistence, циклы/дубли/лимиты/NaN/Inf/
переполнения, транзакционность ошибок, детерминизм, typed ошибки, отсутствие
паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук
без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib ui_dock::, cargo check,

ustfmt --edition 2021 rust/src/ui_dock.rs.


## T-225 — FBX-005: fbx_rig production-hardening (free zai/glm-4.7-flash)

Файл: только 3tone/rust/src/fbx_rig.rs.
Аудит/развитие FBX rig/skin/animation bridge: бинарные структуры/индексы/
лимиты/NaN/Inf/переполнения/циклы иерархии/дубли/имена, typed ошибки,
детерминизм, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib fbx_rig::, cargo check,

ustfmt --edition 2021 rust/src/fbx_rig.rs.


## T-226 — UI-071: ui_text production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/ui_text.rs.
Аудит/развитие UI-текста: шейпинг/перенос строк/DPI/квады/глифы/кернинг/
clip/лимиты длины/размеров/NaN/Inf/переполнения, typed ошибки, детерминизм,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib ui_text::, cargo check,

ustfmt --edition 2021 rust/src/ui_text.rs.


## T-227 — MAT-002: material.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/material.rs.
Аудит/развитие MaterialDesc/параметров/текстур/рефлексии/сериализации:
NaN/Inf/лимиты/дубли/типы/диапазоны, typed ошибки, детерминизм, round-trip,
транзакционность, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib material::, cargo check,

ustfmt --edition 2021 rust/src/material.rs.


## T-228 — REND-012: render.rs production-hardening (free opencode/iceman-free)

Файл: только 3tone/rust/src/render.rs.
Аудит/развитие RenderScene/DrawCommand/камеры/света/материалов/границы
рендера: NaN/Inf/лимиты/переполнения/дубли/порядок, typed ошибки,
детерминизм, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib render::, cargo check,

ustfmt --edition 2021 rust/src/render.rs.


## T-229 — UI-072: ui_dock_ui production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/ui_dock_ui.rs.
Аудит/развитие отрисовки dock UI: табы/сплиттеры/drag-to-dock/float/resize/
hit-test/overlay/лимиты/NaN/Inf/переполнения/детерминизм, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib ui_dock_ui::, cargo check,

ustfmt --edition 2021 rust/src/ui_dock_ui.rs.


## T-230 — UI-073: ui_dialog production-hardening (free cheapseek/beam-contributor)

Файл: только 3tone/rust/src/ui_dialog.rs.
Аудит/развитие UI-диалога: панели/спикер/портрет/перенос строк/choices/
клавиатура+мышь/кэш/лимиты/NaN/Inf/переполнения/детерминизм, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib ui_dialog::, cargo check,

ustfmt --edition 2021 rust/src/ui_dialog.rs.


## T-231 — REND-013: headless.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/headless.rs.
Аудит/развитие headless-рендерера/адаптера: DrawCommand/буферы/пиксели/
clip/scissor/блендинг/лимиты/NaN/Inf/переполнения, typed ошибки, детерминизм,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib headless::, cargo check,

ustfmt --edition 2021 rust/src/headless.rs.


## T-232 — UI-074: ui_hud_anim production-hardening (free opencode/iceman-free)

Файл: только 3tone/rust/src/ui_hud_anim.rs.
Аудит/развитие HUD-анимаций: tween/easing/spring/timeline/состояния/переходы/
bindings/лимиты/NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие
паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук
без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib ui_hud_anim::, cargo check,

ustfmt --edition 2021 rust/src/ui_hud_anim.rs.


## T-233 — SIM-002: particles.rs production-hardening (free opencode/nemotron-3.5-lightning-free)

Файл: только 3tone/rust/src/particles.rs.
Аудит/развитие детерминированной CPU-симуляции частиц: эмиттеры/инстансы/
время/шаг/лимиты/NaN/Inf/переполнения/пулы/детерминизм, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib particles::, cargo check,

ustfmt --edition 2021 rust/src/particles.rs.


## T-234 — GA-086: ga_scene production-hardening (free opencode/crux-alpha-free)

Файл: только 3tone/rust/src/ga_scene.rs.
Аудит/развитие GA-сцены: пространственный индекс/запросы/границы/лимиты/
NaN/Inf/переполнения/детерминизм порядка, typed ошибки, отсутствие паник/
unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук без
времени; не ломать API/существующие тесты.
Проверки: cargo test --lib ga_scene::, cargo check,

ustfmt --edition 2021 rust/src/ga_scene.rs.


## T-235 — ANIM-088: ga_animation production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/ga_animation.rs.
Аудит/развитие GA-анимации: ключевые кадры моторов/easing/сэмплирование/
loop/лимиты/NaN/Inf/переполнения/дубли/детерминизм, typed ошибки, отсутствие
паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук
без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib ga_animation::, cargo check,

ustfmt --edition 2021 rust/src/ga_animation.rs.


## T-236 — CORE-003: nodes.rs production-hardening (free cheapseek/beam-contributor)

Файл: только 3tone/rust/src/nodes.rs.
Аудит/развитие узлов графа/ядер: типы/порты/параметры/limиты/NaN/Inf/
переполнения/ошибки/детерминизм, отсутствие stub/TODO/unwrap/паник,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib nodes::, cargo check,

ustfmt --edition 2021 rust/src/nodes.rs.


## T-237 — ASSET-004: assets.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/assets.rs.
Аудит/развитие AssetManager: search paths/autoload/cache/3PAK mount-unmount/
пути/duplicates/лимиты/NaN/Inf/переполнения/детерминизм/ошибки, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib assets::, cargo check,

ustfmt --edition 2021 rust/src/assets.rs.


## T-238 — JSON-002: json.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/json.rs.
Аудит/развитие строгого JSON-парсера/сериализатора: вложенность/лимиты/
числа/NaN/Inf/overflow/строки/escape/UTF-8/дубли ключей/детерминизм,
typed ошибки, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib json::, cargo check,

ustfmt --edition 2021 rust/src/json.rs.


## T-239 — CORE-004: factory.rs production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/factory.rs.
Аудит/развитие фабрики/регистрации ядер: регистрация core/узлов, дубли/
конфликты/лимиты/порты/типы/ошибки/детерминизм, отсутствие паник/unwrap/TODO,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени; не
ломать API/существующие тесты.
Проверки: cargo test --lib factory::, cargo check,

ustfmt --edition 2021 rust/src/factory.rs.


## T-240 — INPUT-002: input.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/input.rs.
Аудит/развитие ввода редактора/игры: InputState/Snapshot/события/клавиши/
модификаторы/мышь/колесо/edge-переходы/лимиты/NaN/Inf/переполнения/детерминизм,
typed ошибки, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib input::, cargo check,

ustfmt --edition 2021 rust/src/input.rs.


## T-241 — RES-002: resource.rs production-hardening (free opencode/nemotron-3.5-lightning-free)

Файл: только 3tone/rust/src/resource.rs.
Аудит/развитие ResourceArena/ResourceHandle: generation/слоты/лимиты/
переполнения/remove/iter/детерминизм/утечки, typed ошибки, отсутствие паник/
unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук без
времени; не ломать API/существующие тесты.
Проверки: cargo test --lib resource::, cargo check,

ustfmt --edition 2021 rust/src/resource.rs.


## T-242 — DIALOGUE-003: dialogue.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/dialogue.rs.
Аудит/развитие диалоговой системы: JSON-схема/валидация/узлы/условия/
эффекты/циклы/недостижимые узлы/лимиты/NaN/Inf/переполнения/детерминизм,
typed ошибки, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib dialogue::, cargo check,

ustfmt --edition 2021 rust/src/dialogue.rs.


## T-243 — TYPES-002: types.rs production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/types.rs.
Аудит/развитие типов/конверсий: Value/Type/сериализация/валидация/лимиты/
NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие паник/unwrap/TODO,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib types::, cargo check,

ustfmt --edition 2021 rust/src/types.rs.


## T-244 — MATH-002: math.rs production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/math.rs.
Аудит/развитие math/конверсий: Matrix4/Quaternion/Vec3/проекции/NaN/Inf/
переполнения/лимиты/детерминизм, typed ошибки, отсутствие паник/unwrap/TODO,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib math::, cargo check,

ustfmt --edition 2021 rust/src/math.rs.


## T-245 — LOC-002: locale.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/locale.rs.
Аудит/развитие локали: Locale/DialogueStrings/RU default/EN переключение/
форматирование/пустые строки/экранирование/детерминизм/лимиты, typed ошибки
(если есть), отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib locale::, cargo check,

ustfmt --edition 2021 rust/src/locale.rs.


## T-246 — GAME-002: game.rs production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/game.rs.
Аудит/развитие игрового состояния/GAME-слоя: переходы/состояния/счёт/ресурсы/
лимиты/NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие паник/
unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук без
времени; не ломать API/существующие тесты.
Проверки: cargo test --lib game::, cargo check,

ustfmt --edition 2021 rust/src/game.rs.


## T-247 — PROF-002: profile.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/profile.rs.
Аудит/развитие профайлера: FrameProfiler/сэмплы/сводки/окна/метки/лимиты/
NaN/Inf/переполнения/пустые/отрицательные значения, typed ошибки, отсутствие
паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий (без time-dependent
assert по возможности); не ломать API/существующие тесты.
Проверки: cargo test --lib profile::, cargo check,

ustfmt --edition 2021 rust/src/profile.rs.


## T-248 — GA-087: ga_operators production-hardening (free cheapseek/beam-contributor)

Файл: только 3tone/rust/src/ga_operators.rs.
Аудит/развитие GA-операторов: валидация/типы/JSON/executor-тесты/лимиты/
NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие паник/unwrap/TODO,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib ga_operators::, cargo check,

ustfmt --edition 2021 rust/src/ga_operators.rs.


## T-249 — AUDIO-005: audio_graph production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/audio_graph.rs.
Аудит/развитие AudioGraph: prepare/reset/process_block real-time safety,
узлы/связи/шины/лимиты/NaN/Inf/переполнения/циклы/детерминизм, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib audio_graph::, cargo check,

ustfmt --edition 2021 rust/src/audio_graph.rs.


## T-250 — CAM-003: third_person_camera production-hardening (free opencode/iceman-free)

Файл: только 3tone/rust/src/third_person_camera.rs.
Аудит/развитие камер: пресеты/стили/коллизия/зум/сглаживание/anti-clip/
viewmodel/NaN/Inf/переполнения/лимиты/детерминизм, typed ошибки, отсутствие
паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук
без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib third_person_camera::, cargo check,

ustfmt --edition 2021 rust/src/third_person_camera.rs.


## T-251 — AUDIO-006: dsp.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/dsp.rs.
Аудит/развитие DSP-примитивов: фильтры/осцилляторы/огонь/валидация NaN/Inf/
переполнения/лимиты/детерминизм/real-time safety (без аллокаций/блокировок/
паник в process), typed ошибки, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib dsp::, cargo check,

ustfmt --edition 2021 rust/src/dsp.rs.


## T-252 — MESH-002: mesh_import production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/mesh_import.rs.
Аудит/развитие импорта OBJ/мешей: конвенции осей/единиц/масштаба/нормалей/
UV/winding/выбор групп/лимиты/NaN/Inf/переполнения/битые индексы/детерминизм,
typed ошибки, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/
регрессий + benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib mesh_import::, cargo check,

ustfmt --edition 2021 rust/src/mesh_import.rs.


## T-253 — AUDIO-007: audio_bridge production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/audio_bridge.rs.
Аудит/развитие моста core Graph↔AudioGraph: конверсии параметров/узлы/лимиты/
NaN/Inf/переполнения/циклы/real-time безопасность/детерминизм, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib audio_bridge::, cargo check,

ustfmt --edition 2021 rust/src/audio_bridge.rs.


## T-254 — GA-088: ga_field production-hardening (free opencode/iceman-free)

Файл: только 3tone/rust/src/ga_field.rs.
Аудит/развитие GA-полей: тайлы/семплирование/операторы/валидация NaN/Inf/
переполнения/лимиты/детерминизм/бенчмарки, typed ошибки, отсутствие паник/
unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук без
времени; не ломать API/существующие тесты; если в текущем файле есть
compile-ошибки — аккуратно исправить их в рамках задачи.
Проверки: cargo test --lib ga_field::, cargo check,

ustfmt --edition 2021 rust/src/ga_field.rs.


## T-255 — AUDIO-008: audio_nodes production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/audio_nodes.rs.
Аудит/развитие аудио-узлов: генераторы/фильтры/микшер/лимиты/NaN/Inf/
переполнения/real-time safety/детерминизм, typed ошибки, отсутствие паник/
unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук без
времени; не ломать API/существующие тесты.
Проверки: cargo test --lib audio_nodes::, cargo check,

ustfmt --edition 2021 rust/src/audio_nodes.rs.


## T-256 — AUDIO-009: audio_asset production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/audio_asset.rs.
Аудит/развитие WAV/audio_asset: форматы/чанки/лимиты/NaN/Inf/переполнения/
декодирование/round-trip/детерминизм, typed ошибки, отсутствие паник/unwrap/
TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib audio_asset::, cargo check,

ustfmt --edition 2021 rust/src/audio_asset.rs.


## T-257 — AUDIO-010: audio.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/audio.rs.
Аудит/развитие аудио-подсистемы/буферов/микшера/устройств: лимиты/NaN/Inf/
переполнения/real-time safety/очистка/ошибки/детерминизм, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib audio::, cargo check,

ustfmt --edition 2021 rust/src/audio.rs.


## T-258 — GA-089: ga_acoustics production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/ga_acoustics.rs.
Аудит/развитие акустики GA-полей: семплирование/occlusion/reflection/лимиты/
NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие паник/unwrap/TODO,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib ga_acoustics::, cargo check,

ustfmt --edition 2021 rust/src/ga_acoustics.rs.


## T-259 — GA-090: ga_lighting production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/ga_lighting.rs.
Аудит/развитие GA-освещения: источники/материалы/тени/occluders/лимиты/
NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие паник/unwrap/TODO,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib ga_lighting::, cargo check,

ustfmt --edition 2021 rust/src/ga_lighting.rs.


## T-260 — GA-091: ga_precomputed production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/ga_precomputed.rs.
Аудит/развитие предвычисленного GA-ядра: таблицы/проекции/parity/лимиты/
NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие паник/unwrap/TODO,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib ga_precomputed::, cargo check,

ustfmt --edition 2021 rust/src/ga_precomputed.rs.


## T-261 — AUDIO-011: spatial.rs production-hardening (free cheapseek/beam-contributor)

Файл: только 3tone/rust/src/spatial.rs.
Аудит/развитие spatial-аудио: дистанционные модели/absorption/occlusion/pan/
Doppler/GA-инварианты/лимиты/NaN/Inf/переполнения/детерминизм, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib spatial::, cargo check,

ustfmt --edition 2021 rust/src/spatial.rs.


## T-262 — GA-092: ga.rs production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/ga.rs.
Аудит/развитие ядра PGA3D/GA: Motor/Pga3d/операции/конверсии/лимиты/NaN/Inf/
переполнения/детерминизм, typed ошибки GaError, отсутствие паник/unwrap/
TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib ga::, cargo check,

ustfmt --edition 2021 rust/src/ga.rs.


## T-263 — CGA-002: cga.rs production-hardening (free opencode/iceman-free)

Файл: только 3tone/rust/src/cga.rs.
Аудит/развитие CGA3D геометрии: примитивы/пересечения/расстояния/касания/
окружности/сферы/плоскости/translator-rotator-dilator-motor/коллайдеры/лимиты/
NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие паник/unwrap/TODO,
тесты успеха/отказов/границ/регрессий + benchmark-смоук без времени;
не ломать API/существующие тесты.
Проверки: cargo test --lib cga::, cargo check,

ustfmt --edition 2021 rust/src/cga.rs.


## T-264 — MORPH-002: morph.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/morph.rs.
Аудит/развитие morph targets: веса/валидация/лимиты/NaN/Inf/переполнения/
sparse/dense/детерминизм/совместимость skinning/JSON, typed ошибки, отсутствие
паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук
без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib morph::, cargo check,

ustfmt --edition 2021 rust/src/morph.rs.


## T-265 — COMP-002: compress.rs production-hardening (free cheapseek/beam-contributor)

Файл: только 3tone/rust/src/compress.rs.
Аудит/развитие LZ-кодека: лимиты/декодирование/защита от бомб/переполнений/
битых потоков/round-trip/детерминизм/производительность, typed ошибки,
отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий +
benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib compress::, cargo check,

ustfmt --edition 2021 rust/src/compress.rs.


## T-266 — NATIVE-002: native.rs production-hardening (free gemini/gemini-3.5-flash-lite)

Файл: только 3tone/rust/src/native.rs.
Аудит/развитие safe-обёртки нативного рендера/окна: ошибки/лимиты/ресурсы/
жизненный цикл/NaN/Inf/переполнения/детерминизм, typed ошибки, отсутствие
паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий (где возможно без
живого GL); не ломать API/существующие тесты.
Проверки: cargo test --lib native::, cargo check,

ustfmt --edition 2021 rust/src/native.rs.


## T-268 — PHYS-003: physics.rs production-hardening (free cheapseek/iceman-contributor-free)

Файл: только 3tone/rust/src/physics.rs.
Аудит/развитие bounded solver: тела/контакты/ограничения/JSON v1/лимиты/
NaN/Inf/переполнения/детерминизм/транзакционность, typed ошибки, отсутствие
паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий + benchmark-смоук
без времени; не ломать API/существующие тесты.
Проверки: cargo test --lib physics::, cargo check,

ustfmt --edition 2021 rust/src/physics.rs.


## T-267 — FBX-006: fbx.rs real hardening follow-up (free opencode/nemotron-3.5-lightning-free)

Файл: только 3tone/rust/src/fbx.rs.
Предыдущий аудит T-216 не менял файл. Добавь реальные hardening-проверки/
тесты/детерминированный benchmark-smoke без Instant (краевые/битые данные/
лимиты/NaN/Inf/индексы) без поломки API/107 тестов и production unwrap/TODO;
проверки cargo test --lib fbx::, cargo check, rustfmt.

## T-274 — FONT-002: `font.rs` production-hardening (проверка openrouter/toolcall free)

Файл: только `3tone/rust/src/font.rs` (в итоге выполнен на платном слоте DeepSeek
после провала теста `openrouter/scaledown/toolcall:free`: модель вызывала
`shell`/`read`/`edit`, но крупный tool-call оборвался по output limit).
Аудит/развитие шрифтового слоя: TTF-парсер/таблицы/растры глифов/атлас/
кернинг/Unicode/кириллица/лимиты/NaN/Inf/переполнения/детерминизм, typed
ошибки, отсутствие паник/unwrap/TODO, тесты успеха/отказов/границ/регрессий
+ benchmark-смоук без времени; не ломать API/существующие тесты.
Проверки: `cargo test --lib font::`, `cargo check`, rustfmt.

## T-276 — GA-BACKEND-004: OGON-сериализация IR и RU/EN локализация ошибок backend (paid DeepSeek)

Файлы: только `3tone/rust/src/ga_backend/**`, `3tone/rust/src/ga_backend_aliases.rs`,
`3tone/rust/src/ogon.rs` (при необходимости — только аддитивные API; без
`lib.rs`/docs/прочих файлов, без коммитов).

1. **OGON bridge для GA backend**: новый модуль/файлы внутри `ga_backend/`
   (например `ogon_bridge.rs` + подключение в `ga_backend/mod.rs`):
   конвертация `Module`/`Function`/`Inst`/`GaType`/`Signature`/`BladeMask`/
   `Value` в `OgonDocument`/`OgonGraph` (узлы `@Module/@Function/@Inst/
   @Signature/@GaType`, гиперрёбра связей SSA def-use/ret/params, атрибуты
   типов/масок/чисел), и обратная конвертация OGON → IR с валидацией;
   детерминированный порядок (узлы/атрибуты/рёбра), round-trip
   Module→OGON→Module без потери семантики (включая lowered scalar IR и
   GA-инструкции), typed ошибки моста, тесты успеха/отказов/границ/
   round-trip/детерминизма. Использовать существующий `crate::ogon` API
   без дублирующего парсера; без JSON.
2. **RU/EN локализация и алиасы**: `IrError`, `LowerError`, `BackendError`,
   `RuntimeError`, `BackendError`-варианты и пользовательские подписи
   должны иметь русский текст по умолчанию (в стиле крейта) и английский
   через `BackendLocale::En`/метод `localized(locale)`; связать
   `ga_backend_aliases` с backend: канонические English ID остаются, но
   ошибки/названия инструкций/бэкендов/терминов локализуются и принимают
   RU/EN алиасы (`resolve_term`) — чтобы обе языковые группы работали с
   бекендом. Не ломать существующие сигнатуры; новые методы аддитивны.
3. **Проверки**: `cargo test --lib ga_backend::`, `cargo test --lib ogon::`,
   `cargo test --lib ga_backend_aliases::`, `cargo test --lib ga_clifford::`,
   `cargo clippy --all-targets -- -D warnings` (в новых/изменённых файлах
   0 ошибок; внешние игнорируй), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, rustfmt, `cargo doc --no-deps` при возможности. Без
   production unwrap/expect/panic/TODO/new allow/unsafe.
