# T-111..T-114 — параллельная партия систем движка/редактора (31.12.2026)

Получено владельцем: 2026-12-31 17:10 GMT+3 (пока T-102A/C заняты DEMO-004).
Общие ограничения: `Agents.md`/`Owner_Agent.md`; zero-deps, MSRV 1.70,
`unsafe` только в `platform_*.rs`, без `#[allow]` без обоснования, без
`unwrap()`/паник в библиотечном коде, без `TODO`/заглушек, детерминизм,
честные тесты успеха/отказов. Не трогать `docs/`, `gres/`, `3tone/src`,
`3tone/include`, `3tone/docs`, `кир/`, `examples/iso_rpg`, `examples/lan_demo`,
`examples/editor` (заняты T-102A/C/B), `Cargo.toml`. Коммиты/ветки/откаты
запрещены. Локальные проверки на default GNU:
`RUSTFLAGS='--sysroot C:\Users\CD86~1\.rustup\toolchains\stable-x86_64-pc-windows-gnu'`,
`CARGO_TARGET_DIR` — отдельный ASCII temp (`C:\Users\CD86~1\AppData\Local\Temp\opencode\target-tXXX`).
Отчёт по `Agents.md` (фактические время/файлы/команды/результаты/риски).

## T-111 — T-062f FBX BlendShape/Morph (free `cheapseek/beam-contributor`)
Файлы: `3tone/rust/src/fbx.rs`, `3tone/rust/src/fbx_rig.rs`.
Парсинг `BlendShape`/`BlendShapeChannel`/`Geometry Shape` из бинарного/ASCII
FBX в typed-структуры: каналы, `DeformPercent`, `FullWeights`, target shapes,
привязка к control points/геометрии, строгая валидация/лимиты/NaN/усечения,
сериализация/диагностика; тесты на синтетических фикстурах (без внешних
файлов), не ломать существующие `parse_fbx*`/`fbx_rig` API и тесты.

## T-112 — T-076 GPU Motor/DQ palette (free `opencode/iceman-free`)
Файлы: `3tone/rust/src/shader.rs`, `render.rs`, `platform_gl.rs`, `headless.rs`,
`skinning.rs` (и тесты в них).
Реализовать GPU-путь палитры суставов в PGA-моторах/DQS: упаковка `Motor` в
real/dual vec4 (или эквивалент, документированный контракт), GLSL 120/330
ветка/UBO/массивы с sign alignment/Study projection, CPU↔GPU parity на
фиксированных позах (допуск как в ANIMATION_RESEARCH), fallback на
существующий матричный путь при нехватке uniform/ошибке, лимиты/typed
ошибки, тесты headless/platform_gl/шader; не ломать lit/skinned/particles/
reflection и публичные API. Ссылка: `docs/ANIMATION_RESEARCH.md` §3.3/§7.2.

## T-113 — T-031 Render graph nodes (free `opencode/nemotron-3.5-super-vl-free`)
Файлы: `3tone/rust/src/nodes.rs`, `factory.rs`, `runtime.rs`, `render.rs`
(минимально; без изменения существующих контрактов), новые node-типы в этих
файлах. Добавить узлы `Material`, `Camera`, `Scene`, `RenderToTexture` в
граф/фабрику/рантайм: строгие порты/типы/JSON, детерминированная
валидация/ошибки, лимиты, исполнение на CPU/headless (и, где доступно,
command buffer), тесты успеха/отказов/round-trip. Не дублировать
существующие Value/render API; ничего не ломать.

## T-114 — T-087 CGA3D геометрия/зоны (free `opencode/crux-alpha-free`)
Файлы: `3tone/rust/src/cga.rs` (и тесты в нём; без других файлов).
Конформная CGA3D геометрия: точка/плоскость/сфера/окружность/линия,
translator/rotator/dilator/motor, расстояния/пересечения/касания/знак,
зоны слышимости/триггеры/коллайдеры с лимитами/typed ошибками; CPU-тесты
(включая вырожденные/NaN/лимиты) и детерминированные бенчмарки/оценки;
не ломать существующий API `cga.rs`/`cga_deform.rs` и зависимости.

## T-116 — T-078b IK/процедурная анимация: интеграция (free `cheapseek/beam-contributor`)
Файлы: `3tone/rust/src/ga_ik.rs`, `skeleton.rs` (без `skinning.rs` — T-112).
Расширить/интегрировать `ga_ik`: joint limits swing-twist, look-at/aim clamp,
spring, override/blend с keyframe, применение к `Pose`/`SkeletonAsset`;
typed ошибки/лимиты/NaN/вырожденные суставы, детерминизм, тесты на
аналитических оракулах; публичные API `ga_ik` сохранить/дополнить.

## T-117 — T-098 GA-операторы графа (free `opencode/iceman-free`)
Файлы: `3tone/rust/src/ga_field.rs` (при необходимости новый
`3tone/rust/src/ga_operators.rs` + одна строка `pub mod` в `lib.rs`).
Реализовать `GeometricProduct`/`Wedge`/`LeftContraction`/`Sandwich`/`Meet`/
`Join`/`GaBinaryOp`/`GaFieldOperator` с типизированными портами/ошибками/
JSON и тестами executor; см. `docs/tasks/T-098-ga-operators.md` и
`docs/GA_ARCHITECTURE_REVIEW.md`; не ломать существующий API `ga_field`.

## T-118 — EDITOR-003b: оставшиеся команды редактирования сетки (free `opencode/crux-alpha-free`)
Файлы: `3tone/rust/src/mesh_edit.rs` (только).
Проверить текущие команды `EditableMesh` и добавить отсутствующие:
bevel, loop-cut, snap, UV/материальные границы/команды, нормали/валидация
топологии, undo/redo-атомарность; typed ошибки/лимиты/NaN, тесты успеха и
отказов; см. `docs/EDITOR_TOOLING.md` (EDITOR-003) и существующий код.

## T-119 — T-066b/DEMO-003: визуал изометрической RPG-демо (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/examples/iso_rpg/*.rs` (и только они).
Довести визуал DEMO-003: изометрическая камера, рендер сцены/персонажей/
скиннинга/света/частиц/звука, интеграция DialogUI/меню/сохранения по
`docs/tasks/DEMO-003-isometric-rpg.md`; не ломать существующие тесты
`iso_rpg`, production-grade, без заглушек; проверить `cargo test --example iso_rpg`.

## T-176 — ANIM-085: довести T-147/T-136 до зелёного test-target (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/animation.rs`, `3tone/rust/src/animation_controller.rs`
(только эти). Сейчас `cargo test --lib --no-run` падает в `animation.rs:3425`
(`AnimationError::NoTracks` не существует — поправить тест под фактический
вариант/API, не ослабляя проверку), а также проверить, что тесты
`animation::`/`animation_controller::` компилируются и проходят (T-166 уже
починил остальные тесты; live lib компилируется). Плюс довести кэш/бинарный
поиск семплирования из T-147, если не завершено, с бенчмарком до/после;
не ломать публичный API/тесты; zero-deps/MSRV 1.70/без unsafe/unwrap/panic.

## T-177 — T-070b: iso_world — валидация/лимиты/детерминизм/бенчмарк (free `opencode/iceman-free`)
Файл: `3tone/rust/src/iso_world.rs` (только этот).
Аудит и усиление изометрического мира: строгая валидация NaN/Inf/размеров/
координат/лимитов карты/тайлов, детерминизм генерации/обхода/поиска пути,
typed ошибки, edge-cases (пустая карта, границы, переполнения), тесты
успеха/отказов/границ и бенчмарк-смоук; не ломать существующий публичный
API/тесты; zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-190 — DOC-002: публичные API-доки (rustdoc) для движковых модулей
Файлы: `rust/src/*.rs` (точечно, по батчам; поведение не менять).
Аудит владельца показал публичные `pub fn/struct/enum/trait` без `///`-доков
(топ: mesh_edit 54, collision3d 44, net 28, morph 27, plugin 25,
audio_nodes 25, ga_field 24 и др.). Добавить краткие doc-комментарии с
контрактом/ошибками/лимитами/инвариантами для публичных элементов, включить
проверку `#![warn(missing_docs)]` там, где достижимо без ломки, без изменения
кода/поведения; `cargo doc --no-deps` и гейты fmt/clippy/MSRV;
zero-deps/MSRV 1.70. Аудит владельца 19:35: `cargo doc --no-deps` — 0 errors,
22 warnings (unresolved/private links в `cga.rs`, `collision3d.rs`,
`compress.rs`, `dsl.rs`, `execution.rs`, `ga_lighting.rs`, `ga_scene.rs`,
`lod.rs`, `platform.rs` и др.) — включить исправление ссылок в T-190.

## T-189 — DOC-001 (owner/docs): актуализировать архитектурные документы
Обновить `docs/ARCHITECTURE.md`, `docs/ROADMAP.md` и профильные доки под новые
модули (`plugin`, `dsl`, `shader_dsl`, `lod`, `morph`, `ga_ik`,
`ga_operators` и др.) и решения 31.12 (DEMO-004 cancelled, engine-only
roadmap, ссылка на `docs/ENGINE_PRODUCTION_ROADMAP.md`); владелец ведёт сам.

## T-188 — PLAT-002: независимое ревью WIP владельца в платформе/рендере (engine)
Файлы: `rust/src/{platform.rs,platform_win32.rs,native.rs,render.rs,platform_gl.rs}`.
Владелец при разборе demo-инцидента внёс WIP-правки (нарушая разделение ролей):
`Window::set_fullscreen/is_fullscreen` + Win32 borderless fullscreen/DPI-aware
(SetProcessDPIAware), F11 в `HostView::poll_events`, `Renderer::framebuffer_size`
и UI-scissor scaling в `platform_gl`. Нужно независимо отревьюить корректность
и добавить production-тесты: чистая функция планирования fullscreen rect/стиля
(юнит-тесты без окна), валидация `framebuffer_size`/UI scissor для logical↔
physical масштаба (1920×1080 → 2560×1440), отсутствие регрессий
`cargo test --lib platform_gl::`/`platform_win32::`/`native::`, `cargo test
--examples`; убрать/задокументировать временный env `THREETONE_START_FULLSCREEN`
(оставить как документированную опцию или удалить). Без demo-логики;
zero-deps/MSRV 1.70.
Замечания владельца по WIP (проверить/исправить в рамках ревью):
- `native.rs`: магическое `code: 300` (F11 по GLFW-совместимой таблице
  `virtual_key_to_key`: `0x70..=0x7B => 290 + ...`) — вынести в именованную
  константу (`headless::keys`/`input`), добавить тест toggle-логики; событие
  F11 одновременно уходит в игровой input (решить/задокументировать, не
  ломать листенеры).
- `platform_win32.rs` `set_fullscreen(false)`: fallback
  `unwrap_or(Rect{..unwrap_or(1280/720)})` — убрать магические 1280×720,
  восстановление размера после сворачивания/ошибки должно быть
  детерминированным (сохранять windowed client size/rect, проверять
  `SetWindowLongW`/`SetWindowPos`/`GetClientRect` и возвращать typed
  `PlatformError`); `WM_SIZE` при ошибке `GetClientRect` должен иметь
  fallback на lParam (или явную ошибку), а не молча игнорировать resize.
- `resolve_window_creation`: проверить возврат `SetProcessDPIAware` (0 —
  ошибка/уже установлено), не вызывать побочно на каждом создании окна без
  причины; `force_fullscreen` через env — либо документированная опция с
  тестом, либо удалить.
- `render.rs`: `framebuffer_size`/`update_skinned_mesh_vertices`/morph
  валидация — проверить `Box<T>`/контекст-обёртки, тесты на `[0,0]` fallback
  и транзакционность ошибок (старые данные не меняются).
- `platform_gl.rs` UI-scissor/framebuffer_size: тесты logical↔physical
  (1920×1080 → 2560×1440), клиппинг к framebuffer, нулевые/огромные
  значения; GL-контекст опционален (чистые функции — юнит-тесты).

## T-191 — PLAT-003: паритет X11-адаптера с Win32 (engine/platform)
Файлы: `rust/src/platform_x11.rs` (при необходимости общий helper в
`platform.rs`/`render.rs` без ломки API).
Закрыть хвост, выявленный ревью T-188:
- `GlxContext` должен forward-ить `Renderer::framebuffer_size` (реальные
  размеры drawable через X11/GLX API или query) и
  `Renderer::update_skinned_mesh_vertices` (транзакционно, как в
  `platform_gl`/`WglContext`), чтобы Linux native-путь не получал fallback
  `[0,0]`/default-ошибку GPU morph-обновлений;
- проверить соответствие `Window` trait (`set_fullscreen`/`is_fullscreen`:
  либо реализовать через `_NET_WM_STATE_FULLSCREEN`/XSendEvent с
  проверкой ошибок и typed `PlatformError`, либо явно задокументировать
  неподдерживаемый no-op на X11; без `unsafe` вне `platform_*.rs`);
- проверить `virtual_key_to_key`/F11-коды на GLX/X11 (F11 = 300) и
  `framebuffer_size` fallback;
- тесты: чистые функции/state-machine и unit-тесты без X-сервера + при
  наличии Linux-стенда smoke; zero-deps/MSRV 1.70; demo-логику не трогать.
  (Если Linux-стенд недоступен — код-ревью + `cargo check` под Linux
  невозможен, минимум `rustfmt`/чистые тесты; отметить риск.)

## T-181 — PHYS-002: динамические тела и ограничения (systems)
Файлы: новый `rust/src/physics.rs` + точечно `lib.rs` (`pub mod physics;`).
Реализовать детерминированный bounded-солвер динамических тел (масса/инерция,
гравитация, демпфирование, линейные/угловые импульсы, контакт с плоскостью/
AABB/сферой, ограничения дистанции/шарнира), стабильный порядок разрешения
контактов, лимиты тел/итераций/solver-пар, typed `PhysicsError` (NaN/Inf/
вырожденная масса/лимиты), JSON round-trip конфигурации, тесты успеха/
отказов/границ/детерминизма и бенчмарк-смоук; zero-deps/MSRV 1.70/без
unsafe/unwrap/panic/TODO; не трогать demo/примеры.

## T-182 — AUDIO-004: шины/сабмиксы в AudioGraph (engine)
Файлы: `rust/src/{audio_graph.rs,audio_nodes.rs,audio_bridge.rs}` (только эти).
Добавить аддитивно именованные шины/сабмиксы (bus routing, master/send,
bounded число шин, лимиты, real-time safety в process_block — без аллокаций/
блокировок/panic), валидацию NaN/Inf/циклов маршрутизации, typed ошибки,
JSON/round-trip пресета, детерминизм и тесты успеха/отказов/границ;
существующий публичный API и тесты не ломать; zero-deps/MSRV 1.70.

## T-187 — DIALOGUE-002: production-контракт валидации диалогов (paid slot DeepSeek, ex-T-170)
Файл: `rust/src/dialogue.rs` (только он; не трогать demo/examples/lib.rs).
Решение владельца по продукту:
- циклы (linear `next` и choice-переходы, включая self-loop) — легальный
  продукт-кейс (существующий контракт `session_linear_cycle_allows_loops`),
  валидация НЕ должна их запрещать; защита от бесконечности — существующие
  лимиты шагов/условий/размера графа;
- недостижимые узлы (не достижимые BFS из `start` по `next` и choice
  targets) — **НЕ ошибка `validate()`/`parse()`** (ревью 19:22: жёсткая
  ошибка ломает существующие `ui_dialogue::` тесты, например
  `UnreachableNode("after")`); вместо этого неломающий диагностический
  BFS-метод `unreachable_nodes(&self) -> Vec<String>`/strict-режим отдельно,
  не вызываемый из `validate()`/`to_json()`/`from_json()`; реальная BFS без
  stub-функций;
- T-170 ранее добавил `has_next_cycle`/`collect_reachable` как заглушки
  (возвращали false/ничего), что ломало 33 теста; владелец самовольно удалил
  этот блок при разборе падений — это нарушение роли, теперь нужно
  реализовать контракт корректно через субагента.
Требуется: реализовать BFS недостижимости, не запрещать циклы, добавить
тесты: линейный цикл валиден и исполняется, choice-цикл валиден, недостижимый
узел отклоняется, JSON round-trip/ошибки, отсутствие регрессий всех 81
`dialogue::` и `ui_dialogue::` тестов; `cargo test --lib dialogue::`,
`cargo test --lib ui_dialogue::`; rustfmt; zero-deps/MSRV 1.70/без unsafe/
unwrap/panic/TODO.

## T-179 — REND-009: кэш GL-программ/uniform-локаций и безопасный hot-reload (engine)
Файлы: `rust/src/{platform_gl.rs,shader.rs}` (только движок; demo не трогать).
Сделать детерминированный кэш скомпилированных GL-программ и их
uniform/attribute-локаций по ключу (vertex+fragment source + GLSL version),
переиспользование между материалами/кадрами, лимит записей (LRU/clear),
инвалидацию по изменению источника (hot-reload) без утечек GL-объектов,
typed ошибки/fallback на matrix/fixed-function путь, тесты на детерминизм
ключей/лимиты/инвалидацию и бенчмарк-смоук; zero-deps/MSRV 1.70/без unsafe
вне `platform_*.rs`/без unwrap/panic в lib-коде; rustfmt.
Детали приёмки:
- чистый ключ кэша (например `ShaderCacheKey { version, vertex_hash, fragment_hash }`
  или эквивалент на BTreeMap, без std RandomState/HashMap недетерминизма);
- лимит `MAX_CACHED_PROGRAMS` + вытеснение/clear с `glDeleteProgram`, без
  утечек; повторный `load_custom_shader` с тем же именем/источником — явная
  семантика (idempotent no-op или reload с удалением старого program);
- hot-reload API (например `reload_custom_shader(source) -> Result<ReloadOutcome>`),
  при ошибке компиляции старый program остаётся рабочим (транзакционность);
- кэш uniform/attribute-локаций переиспользуется, не запрашивается заново на
  каждый draw; отсутствующие uniform'ы кэшируются как `-1`;
- модульные тесты чистых функций ключа/лимита/state-machine hot-reload без
  GL-контекста + GL-тесты там, где контекст доступен; `cargo test --lib
  platform_gl::`, `cargo test --lib shader::`, гейты fmt/clippy/MSRV.
- дефект, найденный владельцем при чтении (19:37): `delete_textures_for_drop`
  (platform_gl.rs ~2896) удаляет built-in `shaders.destroy()`, ui/reflection
  программы, но НЕ удаляет `custom_shaders` (утечка GL-программ при
  shutdown/drop) и не очищает `custom_materials`; исправить с `use_program(0)`
  + `delete_program` для каждого custom program, очисткой карты и тестом на
  state-machine очистки; `upload_custom_material` при ошибке после компиляции
  программы не должен оставлять частично загруженный shader/материал
  (транзакционность).

## T-180 — EDITOR-005: единый CommandHistory/undo-redo для редактора (editor tools)
Файлы: `examples/editor/*.rs` (только редактор; `rust/src` не трогать).
Ввести/расширить общий `CommandHistory` для операций редактора (сцена/
материалы/меши/риггинг/локации): детерминированные id, транзакционность
(ошибка не оставляет частичных мутаций), bounded undo/redo лимиты,
группировка batch как одна запись, сериализация/round-trip истории при
необходимости, горячие клавиши Ctrl+Z/Ctrl+Y, тесты успеха/отказов/границ
и бенчмарк-смоук; не ломать существующие панели/инструменты/тесты
(`cargo test --example editor`), русская локализация; zero-deps/MSRV 1.70.

## Бэклог только движок/редактор/системы (DEMO-004 снято; на следующие слоты)

- **T-179 — REND-009 (engine)**: кэш/переиспользование GL-программ и
  uniform-локаций по ключу (shader source + defines + version), безопасная
  инвалидация при hot-reload, лимиты, тесты на детерминизм/fallback.
- **T-180 — EDITOR-005 (editor tools)**: единый CommandHistory/undo-redo для
  всех операций редактора (сцена/материалы/меши/риггинг), детерминированные
  id, транзакционность, тесты.
- **T-181 — PHYS-002 (systems)**: динамические тела/импульсы/ограничения
  (bounded solver, детерминированный порядок, typed ошибки, бенчмарк-смоук).
- **T-182 — AUDIO-004 (engine)**: шины/сабмиксы в AudioGraph, лимиты,
  real-time safety, round-trip пресетов, тесты.
- **T-183 — PLAT-001 (engine)**: платформенный таймер/часы и
  high-resolution sleep без unsafe вне platform_*.rs, тесты/документация
  границ.
- **T-184 — TOOL-001 (editor tools)**: валидатор ассетов/сцен в CLI
  (`validate-scene`/`lint-native`) с отчётом и кодами выхода.
- **T-186 — HARDEN-002 (engine/editor)**: аудит `unwrap/expect/panic` в
  `ui_hud.rs`, `ui_hud_anim.rs`, `ui_node_editor.rs`, `ga_field.rs` —
  отделить тестовые хелперы от production-путей, заменить production
  `unwrap/expect` на typed-ошибки/Result с контекстом, добавить тесты на
  отказы; поведение успешных путей сохранить. Заодно: `headless::BindingError`
  — единственный публичный `*Error` без `Display`/`Error` (аудит владельца),
  добавить реализации и тест.
  **Исправленный аудит владельца 20:05** (первый срез до *последнего*
  `#[cfg(test)]` был ошибочным: в `ui_hud_anim.rs` строка
  `.split_once("#[cfg(test)]")` внутри теста сдвинула границу). При корректном
  срезе до *первого* `#[cfg(test)]` в строке production-кода
  `unwrap()`/`.expect()`/`panic!`: **0** в `ui_hud.rs`, `ui_hud_anim.rs`,
  `ga_field.rs`, `ui_node_editor.rs`. Остались только ложные срабатывания
  `self.expect(...)` парсеров (`dsl.rs` 11, `json.rs` 3) и 3 доказанных
  инварианта (`types.rs` 2 `.expect("built-in ... valid")`, `shader_dsl.rs`
  `.expect("token list has eof")`). Фактический объём T-186:
  (1) добавить `Display`/`Error` для `headless::BindingError` + тест;
  (2) проверить/задокументировать 3 invariant-expect (или заменить на
  `debug_assert`/typed ошибку, если доказуемость неочевидна);
  (3) опционально проверить, что в новых батчах не появляются production
  `unwrap/panic` (без включения `unwrap_used` в общий clippy). Приоритет P2.
- **T-185 — RUSTFMT/CLIPPY/MSRV cleanup (engine)**: `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets` падает: `image.rs:974` использует unstable в 1.70 `int_roundings` (заменить на совместимую арифметику `(a + b - 1) / b` с checked-проверками); после фикса перепроверить MSRV. `cargo fmt --check` сейчас
  падает (дрейф в `audio_bridge.rs`, `dsl.rs`, `environment_kit.rs`,
  `execution.rs`, `fbx.rs`, `ga_field.rs`, `lib.rs`, `mesh_edit.rs` и др.);
  `cargo clippy --all-targets -- -D warnings` — **185 ошибок** (pedantic/
  unused/ignore-without-reason и т.п.), топ по файлам: animation 16, net 15,
  platform_gl 15, mesh_edit 14, shader_dsl 12, nodes 11, dsl 10, ga_field 9,
  animation_controller 8, morph 8, fbx 7, lod 7, audio_asset 5, image 4,
  ga_ik 4. Нужно привести fmt и clippy к нулю без изменения поведения;
  `#[ignore]` — с причиной; мёртвый код либо использовать, либо удалить/
  документировать; отдельным проходом (можно разбить на T-185a/b по файлам).

## T-185 — RUSTFMT/CLIPPY/MSRV cleanup (engine, paid slot DeepSeek, ex-T-178)
Файлы: `rust/src/**/*.rs` + при необходимости `examples/**/*.rs` (без
изменения логики demo). Привести к нулю:
- `cargo fmt --check` (было 22 hunk'а в 11 файлах);
- `cargo clippy --all-targets -- -D warnings` (было 185 ошибок: animation 16,
  net 15, platform_gl 15, mesh_edit 14, shader_dsl 12, nodes 11, dsl 10,
  ga_field 9, animation_controller 8, morph 8, fbx 7, lod 7, audio_asset 5,
  image 4, ga_ik 4 и др.) — без отключения линтов/необоснованных allow;
  `#[ignore = "reason"]`; мёртвый код удалить/использовать;
- `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets` (image.rs:974
  int_roundings; main.rs:914 bin test Node private/args).
Проверки: fmt/clippy/MSRV + `cargo test --lib` (1652 passed) + `cargo test
--examples` (11/51/43/48). Коммиты/откаты запрещены.

## T-178 — ENGINE-FIX: зелёный `cargo test --lib` для движковых/системных модулей (paid slot DeepSeek, ex-T-112/T-120/T-125/T-135)
DEMO-004 снято с разработки; задача только по движку/системам (без demo-задач).
Сейчас `cargo test --lib` — 1639 passed, 11 failed:
1. `shader::tests::skinned_dq_lit_shaders_validate_reflect_and_expose_contract` —
   `ShaderProgram::reflect` не видит `a_joints`/`a_weights` в GLSL330-варианте
   DQ-шейдера (там `in vec4 ...`, а рефлексия понимает только `attribute`);
   научить `collect_declarations`/`parse_declaration` считать top-level `in`
   vertex-атрибутами для vertex-стадии (fragment `in` — varyings, не атрибуты).
2. `platform_gl::tests::dq_palette_packing_is_deterministic_and_transactional` —
   `pack_motor_dual_quaternion` нормализует мотор полной нормой (включая dual),
   из-за чего huge-translation мотор [1, 2e38] «нормализуется» и не отвергается;
   нормализовать по длине real-части, сохранять dual, проверять конечность
   translation = 2*qd*conj(qr) в f32-диапазоне; валидные моторы должны давать
   те же real/dual.
3. `nodes::tests::material_camera_scene_kernels_validate_and_are_deterministic`,
   `nodes::tests::render_to_texture_validates_and_returns_honest_gpu_error`,
   `nodes::tests::render_to_texture_rejects_invalid_bounds_and_bad_inputs` —
   `register_core_kernels` не регистрирует `ConstantText` (тесты используют
   `add_constant(..., "text", ...)`); добавить ядро/регистрацию `ConstantText`
   (и при необходимости в factory), проверить ожидаемые сообщения
   `out of range`/`GPU context unavailable`, не ослабляя тесты.
4. `net::tests::coop_action_event_ack_and_resync_flow` — идемпотентный повтор
   `submit_coop_action` возвращает `Pending` вместо сохранённого `Ready`;
   не перетирать phase существующей записи значением повторного запроса;
   `net::tests::world_event_decode_rejects_non_monotonic_seq_and_invalid_kind`
   — `Packet::encode` для `WorldEvents` должен валидировать `actor_slot`
   (>MAX_PLAYERS отклонять).
5. `morph::cpu_gpu_parity_via_headless_vertex_update` — тест вызывает
   `cb.push(...)` без `cb.begin()` (NotRecording); добавить `begin()` в тесте
   либо исправить контракт, не ослабляя parity-проверку.
6. `mesh_edit::tests::material_slot_remove_remaps_faces_and_validates` —
   `remove_material_slot` проверяет `len <= 1` раньше `index`/`fallback`
   диапазонов: для пустой палитры `remove_material_slot(5, 0)` должен давать
   `MissingMaterialSlot(5)`; поправить порядок проверок.
   `mesh_edit::tests::bevel_interior_grid_edge_creates_corner_faces` —
   bevel внутреннего ребра оставляет boundary-рёбра (report не пуст);
   довести генерацию corner faces/сшивку до закрытой топологии.
7. `ga_lighting::tests::sh9_and_octahedral_oracles_roundtrip_and_compare` —
   `sh.rotated(&Motor::from_axis_angle([0,1,0],0.3,[0,0,0]))` возвращает
   InvalidSample; найти причину (transform_direction/normalize3/нулевой
   вектор направления) и исправить, сохранив parity-проверку с оракулом.

Файлы: `rust/src/{shader.rs,skinning.rs,platform_gl.rs,nodes.rs,factory.rs,net.rs,morph.rs,mesh_edit.rs,ga_lighting.rs}`
(не трогать `examples/lan_demo/**`, `environment_kit.rs`/`native_scene.rs` —
DEMO-004 снято; `lib.rs` не трогать). Прогнать `cargo test --lib` до
1639+ passed, 0 failed; rustfmt по своим; zero-deps/MSRV 1.70/без unsafe вне
platform/unwrap/panic в lib-коде. Коммиты/откаты запрещены.

## T-175 — CHAR-001: character_controller — валидация/детерминизм/лимиты/бенчмарк (free `opencode/nemotron-3.5-lightning-free`, ex-T-170)
Файл: `3tone/rust/src/character_controller.rs` (только этот).
Аудит и усиление контроллера персонажа: строгая валидация NaN/Inf/скоростей/
ускорений/шага/углов/лимитов, детерминированный fixed-step (coyote time,
jump buffer, ground check, step-up/slope), корректные границы (нулевой/
огромный dt, вырожденные коллизии), typed ошибки, тесты успеха/отказов/
границ и бенчмарк-смоук; не ломать существующий публичный API/тесты;
zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-174 — UI-064: ui_hud — retained HUD: валидация/лимиты/детерминизм/бенчмарк (free `opencode/iceman-free`, ex-T-168)
Файл: `3tone/rust/src/ui_hud.rs` (только этот).
Аудит и усиление retained HUD: строгая валидация анкоров/flex/grid/размеров/
NaN/Inf/лимитов узлов и привязок, детерминированный layout/порядок обхода,
корректные edge-cases (нулевые/отрицательные размеры, пустые контейнеры,
глубокая вложенность), typed ошибки, тесты успеха/отказов/границ и бенчмарк-
смоук; не ломать существующий публичный API/тесты (включая FP-HUD из T-121);
zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-173 — GA-085: ga_operators — валидация/JSON/executor-тесты/бенчмарки (free `cheapseek/iceman-contributor-free`, ex-T-169)
Файл: `3tone/rust/src/ga_operators.rs` (только этот; `ga_field.rs` уже закрыт).
Аудит и усиление GA-операторов графа: строгая валидация ролей/алгебры/градов/
контекста/NaN/Inf/лимитов, JSON schema v1 round-trip (неизвестные ключи/версии
отклоняются), детерминированное применение `MotorOperator` к `GaField`,
executor-тесты с локальным `NodeKernel`-адаптером (успех/отказ), бенчмарк-
смоук; не ломать существующий API/тесты; zero-deps/MSRV 1.70/без unsafe/
unwrap/panic/TODO.

## T-172 — ARTBOOK-006: оставшиеся пропсы DEMO-004 (фонтан/бочки/фонари/кузница) + полировка дома/рынка (free `opencode/iceman-free`, ex-T-167)
Файлы: `3tone/rust/src/environment_kit.rs`, `3tone/rust/src/native_scene.rs`,
`3tone/examples/editor/locations/dvor_u_prohoda.native.json` (генерация).
Осталось из ARTBOOK-005: (1) `ArtbookFountain`: чаша/бортик/пьедестал/струя
воды (несколько ярусов); (2) `ArdenBarrel`: доски/обручи/крышка (выразительный
силуэт, не цилиндр-примитив); (3) фонари (`LiorHangingLantern`/фонарный столб):
столб, кронштейн, рама, стекло, тёплое emissive; (4) `ArtbookForge`: горн,
наковальня, труба, меха/инструменты, навес; (5) при возможности усилить
`ArtbookHouse` (больше фахверковых балок/окон/черепицы) и `ArtbookMarket`
(товары/полосатый тент читаемее). Сохранить якоря/динамику/один портал/
открытый коридор; тесты состава/детерминизма; перегенерировать JSON (LF без
BOM); `environment_kit::`/`native_scene::`; rustfmt; zero-deps/MSRV 1.70.

## T-171 — T-087b: cga_deform — валидация/лимиты/детерминизм/бенчмарки (free `opencode/crux-alpha-free`)
Файл: `3tone/rust/src/cga_deform.rs` (только этот; `cga.rs` уже закрыт T-114).
Аудит и усиление CGA-деформаций: строгая валидация NaN/Inf/вырожденных
параметров/лимитов, транзакционность (ошибка не оставляет частичных мутаций),
детерминизм, round-trip JSON при наличии, typed ошибки, тесты успеха/отказов/
границ и бенчмарк-смоук; не ломать существующий публичный API/тесты;
zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-170 — T-065b: dialogue — валидация/лимиты/детерминизм и бенчмарк-смоук (free `opencode/nemotron-3.5-lightning-free`)
Файл: `3tone/rust/src/dialogue.rs` (только этот).
Аудит и усиление: строгая валидация JSON-схемы/условий/эффектов/лимитов
узлов/ветвлений/строк, защита от циклов/недостижимых узлов, NaN/Inf в
числовых условиях, детерминизм state machine, typed ошибки, тесты успеха/
отказов/границ и бенчмарк-смоук; не ломать существующий публичный API/
тесты; zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-168 — UI-063: ui_hud_anim — tween/easing/spring валидация, лимиты, детерминизм (free `opencode/iceman-free`, ex-T-162)
Файл: `3tone/rust/src/ui_hud_anim.rs` (только этот).
Аудит и усиление: строгая валидация NaN/Inf/отрицательных/огромных dt и
длительностей, лимиты активных анимаций/треков, детерминизм tween/easing/
spring при фиксированном dt, typed ошибки, корректные границы (0/1, переполнение
времени, отмена/завершение), тесты успеха/отказов/границ и бенчмарк-смоук;
не ломать существующий публичный API/тесты; zero-deps/MSRV 1.70/без unsafe/
unwrap/panic/TODO.

## T-169 — GA-084: ga_animation — ключевые кадры моторов/easing/валидация/бенчмарки (free `cheapseek/iceman-contributor-free`, ex-T-164)
Файл: `3tone/rust/src/ga_animation.rs` (только этот).
Аудит и развитие: строгая валидация NaN/Inf/пустых/дублирующихся ключей/
времени, лимиты треков/ключей, детерминированная выборка Motor::slerp/nlerp
и easing, round-trip JSON при наличии, typed ошибки, тесты успеха/отказов/
границ и бенчмарк-смоук; не ломать существующий публичный API/тесты;
zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-167 — ARTBOOK-005: полный проход по builder-геометрии пропсов DEMO-004 (free `opencode/iceman-free`, ex-T-163)
Файлы: `3tone/rust/src/environment_kit.rs`, `3tone/rust/src/native_scene.rs`,
`3tone/examples/editor/locations/dvor_u_prohoda.native.json` (генерация).
T-163 закрыл мощение/небо/портал/позиции; остался полный ремоделинг пропсов:
(1) `build_artbook_house`: выраженные фахверковые балки на фасадах, выступающий
верхний этаж/фронтон (jettied), окна-ниши с тёплым светом и рамами,
двускатная черепичная крыша с коньком/свесами, труба;
(2) `build_artbook_market`: наклонный полосатый тент (чередование полос
двух материалов/цветов, свисающие края), прилавок с товарами (корзины,
бутыли/кувшины, ящики, связки), 4 стойки, задняя перегородка;
(3) колодец (`build_*well*` или где в сцене): каменный сруб, столбы,
двускатная крыша, ворот с цепью/ведром; (4) фонтан: чаша/бортик/струя/
пьедестал; (5) бочки: доски/обручи/крышка; ящики: рама/доски/крестовины;
(6) фонари: столб/кронштейн/подвесной фонарь с рамой и стеклом; (7)
кузница: горн, наковальня, труба, меха/инструменты, навес; (8) при
необходимости добавить группы мелких пропсов по краям/дальнему плану, не
ломая лимиты/якоря/открытый коридор и единственный `ArtbookPortal`.
Обновить/добавить тесты, перегенерировать JSON, проверить
`environment_kit::`, `native_scene::`; коммиты/откаты запрещены; rustfmt.

## T-166 — TEST-FIX: починить компиляцию `cargo test --lib --no-run` в несвязанных тестах (free `opencode/iceman-free`)
Файлы: `rust/src/{nodes.rs,morph.rs,render.rs,ga_field.rs,net.rs,baking.rs,skinning.rs,ga.rs,dsl.rs,ga_operators.rs,factory.rs,plugin.rs,lod.rs,mesh_edit.rs,image.rs,ga_acoustics.rs}`
(только тестовые модули/импорты; НЕ трогай `ui_core.rs`, `environment_kit.rs`,
`native_scene.rs`, `animation*.rs`, `third_person_camera.rs`, `math.rs`,
`audio_asset.rs`, `audio_bridge.rs`, `collision3d.rs`, `ik_chain.rs`,
`examples/**` — там работают другие агенты; `lib.rs` НЕ трогай).
Сейчас `cargo test --lib --no-run` падает ~40+ ошибками в тестах: `Vertex3`
не найден, `mesh3` не найден, `AnimationError::NoTracks`,
`BakeConfigError::{UnexpectedAssetType, Execution}`, `Canvas::{blend,get}`,
`Motor::from_translation`, `SkinInstance::set_palette_from_pose`,
несовпадения типов в тестах morph/render/ga_field/net/skinning и т.п.
Нужно: исправить тестовые модули/импорты под фактический публичный API
(не ослаблять проверки, не удалять тесты без возврата эквивалентных, не
менять production-поведение; если тест проверяет несуществующую функцию —
адаптируй к реальному API или добавь эквивалентный тест), прогнать
`cargo test --lib --no-run` до зелёного по этим файлам и затем
`cargo test --lib <module>::` по возможности. zero-deps/MSRV 1.70; rustfmt.

## T-165 — AUDIO-003: WAV/audio_asset + audio_bridge — лимиты/round-trip/бенчмарки (free `opencode/nemotron-3.5-lightning-free`)
Файлы: `3tone/rust/src/audio_asset.rs`, `3tone/rust/src/audio_bridge.rs` (только эти).
Аудит и усиление: строгие лимиты размера/частоты/каналов/кадров WAV, валидация
NaN/Inf/параметров, typed ошибки, детерминированный round-trip encode/decode
WAV, корректные границы буферов, real-time safety бриджа, тесты успеха/
отказов/границ и бенчмарк-смоук; не ломать существующий публичный API/тесты;
zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-164 — T-043b: math.rs — валидация/эквивалентность Matrix4/Quaternion ↔ GA (free `cheapseek/iceman-contributor-free`)
Файл: `3tone/rust/src/math.rs` (только этот).
Аудит и усиление: строгая валидация NaN/Inf/вырожденных матриц/кватернионов,
эквивалентность преобразований Matrix4/Quaternion и PGA3D Motor/point/plane
(тесты против `ga.rs` — только чтение), детерминизм, typed ошибки/лимиты,
тесты успеха/отказов/границ и бенчмарк-смоук; не ломать существующий
публичный API/тесты; zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-163 — ARTBOOK-004: прицельная переработка пропсов/неба DEMO-004 (free `opencode/iceman-free`, ex-T-132/T-157)
Файлы: `3tone/rust/src/environment_kit.rs`, `3tone/rust/src/native_scene.rs`,
`3tone/examples/editor/locations/dvor_u_prohoda.native.json` (генерация).
Продолжение T-157 (частично сделанного: мощение/cobblestone, приглушение
эмиссивов, деревья, спицы телеги). Сделать прицельно по builder-функциям:
1) небо: облака/«дымка» сейчас выглядят как размытые тёмные пятна — сделать
мягкие светлые/пастельные облака на dusk-градиенте (или лёгкие перистые
полосы), звёзды мягче/мельче, без чёрных клякс;
2) портал: «занавес» — почти чёрный квадрат; сделать глубину/градиент/
рамку/руны читаемыми (тёмно-синий с мягким внутренним свечением и
вертикальными рунами, без неона на полэкрана);
3) дом (ArtbookHouse): фахверк с выраженными балками, нависающий/выступающий
верхний этаж/фронтон, окна с тёплым светом, черепичная двускатная крыша,
труба; рынок (ArtbookMarket): полосатый наклонный тент (настоящие полосы
материала/цвета), прилавок с товарами (корзины/бутыли/ящики), стойки;
колодец с крышей/воротом/ведром; фонтан с чашей/струёй/бортиком; бочки с
обручами и досками; ящики с обрешёткой/крестовинами; фонари на кронштейнах
с подвесным фонарём (стекло/рама); кузница с горном/наковальней/трубой/
мехами; 4) добавить безопасные группы пропсов по краям/дальнему плану
(кусты/цветы/грибы/бочки/ящики), не ломая лимиты/якоря/открытый коридор и
единственный `ArtbookPortal`; обновить/добавить тесты, перегенерировать
JSON (LF без BOM, формат генератора), проверить `environment_kit::`,
`native_scene::`; коммиты/откаты запрещены; rustfmt по своим.

## T-162 — UI-062: ui_core — фокус/роутинг ввода/clip-стек под стрессом (free `opencode/iceman-free`)
Файл: `3tone/rust/src/ui_core.rs` (только этот).
Аудит и усиление: детерминированный роутинг ввода (focus/hover/capture/
drag/scroll), корректный clip-стек и вложенные клипы, edge-cases (нулевые/
отрицательные размеры, NaN/Inf координаты, глубокая вложенность, лимиты
элементов/слоёв), typed ошибки/валидация, тесты успеха/отказов/границ и
бенчмарк-смоук; не ломать существующий публичный API/тесты; zero-deps/
MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-161 — T-048b: ga_acoustics — occlusion/reflection/лимиты/бенчмарки (free `opencode/iceman-free`)
Файл: `3tone/rust/src/ga_acoustics.rs` (только этот).
Аудит и развитие CPU PoC «звук × меш пространства»: детерминированные
модели затухания/окклюзии/ранних отражений через GA-поля без аллокаций в
горячем цикле (или bounded), строгая валидация NaN/Inf/лимитов, typed
ошибки, эквивалентность оракулу/аналитике, тесты успеха/отказов/границ и
бенчмарк-смоук; не ломать существующий публичный API/тесты; zero-deps/
MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-160 — CAM-002: третье лицо — коллизия/зум/прицел в обновлённой сцене (free `opencode/iceman-free`, ex-T-133/T-153)
Файлы: `3tone/examples/lan_demo/main.rs`, `location.rs`, `3tone/rust/src/third_person_camera.rs` (только эти; `render_scene.rs`/`characters.rs` не трогай).
Проверить/довести третье лицо (F3) в новой сцене без фланговых арок:
коллизия камеры с новыми стенами/порталом/террасами/рынком/кузницей
(камера не проходит сквозь геометрию и не застревает в коллиматорах),
плавный зум/дистанция, корректный raycast-прицел через портал/ворота/лавку,
стабильность при беге/прыжке/приседе, детерминизм, тесты (collision/
camera proxies/location) и живые/overlay скриншоты F3 у портала, у рынка,
на балконе/у стены; приложи пути. Не трогай lib.rs и чужие файлы; коммиты/
откаты запрещены; rustfmt по своим; zero-deps/MSRV 1.70.

## T-159 — T-026b: image.rs — экспорт PNG/BMP/TGA, детерминизм и round-trip (free `opencode/iceman-free`)
Файл: `3tone/rust/src/image.rs` (только этот; T-152 уже закрыл декодер —
не ломай его тесты/лимиты). Аудит и усиление энкодеров/экспорта: корректная
запись 1/2/4/8-bit PNG (палитра/trns/IDAT/CRC), граничные размеры/лимиты,
typed ошибки, детерминизм байт-в-байт, round-trip encode→decode для всех
поддерживаемых форматов/битностей, тесты успеха/отказов/границ, benchmark-
смоук; не ломать существующий публичный API/тесты; zero-deps/MSRV 1.70/без
unsafe/unwrap/panic/TODO.

## T-158 — T-061b: mesh_import.rs — строгий OBJ-импорт, лимиты и тесты (free `opencode/iceman-free`)
Файл: `3tone/rust/src/mesh_import.rs` (только этот).
Аудит и усиление OBJ-импорта: строгие лимиты вершин/граней/индексов/строк,
валидация NaN/Inf/индексов/вырожденных граней/нормалей/UV, корректная
конвертация осей/единиц (T-061), typed ошибки на все отказы, детерминизм,
тесты успеха/отказов/границ/больших и повреждённых файлов, benchmark-смоук;
не ломать существующий публичный API/тесты; zero-deps/MSRV 1.70/без
unsafe/unwrap/panic/TODO.

## T-157 — ARTBOOK-003: переработка геометрии/пропсов и текстур DEMO-004 (free `opencode/iceman-free`, ex-T-132/T-154)
Файлы: `3tone/rust/src/environment_kit.rs`, `3tone/rust/src/native_scene.rs`,
`3tone/examples/editor/locations/dvor_u_prohoda.native.json` (генерация),
`3tone/examples/editor/location_scene.rs` (только если нужно для света).
Скриншоты владельца всё ещё показывают: мощёную площадь с регулярной
сеткой/швами, крошечные «коробочные» пропсы, гигантские плоские жёлтые/
бирюзовые диски-свечения у бразиров/портала, тёмную сцену. Нужно:
1) убрать «сетку» мощения — процедурная текстура/UV-развёртка irregular
cobblestone с мягкими швами/вариацией (никаких чёрных линий сетки);
2) уменьшить/приглушить эмиссивы и свечения бразиров/факелов/портала (GlowFire/
GlowTeal/Rune: albedo ближе к 0.5–0.7, меньше/тоньше flame-геометрия, не
диск на пол-экрана; point-light radius/intensity сдержанные), поднять
ambient/экспозицию так, чтобы материалы читались в сумерках;
3) переработать ключевые пропсы по артбуку `кир/окружение`: деревья —
ветвистый ствол + 5–9 многослойных кластеров листвы (не шары/диски);
кусты/цветы/грибы/кристаллы/папоротник группами; дом — фахверк с балками,
нависающий фронтон, черепица, труба; рынок — полосатый тент, прилавок с
товарами; колодец с крышей; фонтан; телега со спицами; бочки с обручами;
ящики с обрешёткой; фонари на столбах; кузница с горном/наковальней/трубой;
4) сохранить один центральный `ArtbookPortal`, якоря/динамику и открытый
коридор спавн→портал; обновить тесты состава/палитры/арок; перегенерировать
JSON (LF без BOM, формат генератора); rustfmt; проверки `environment_kit::`,
`native_scene::`, `--example editor`.

## T-156 — T-090c: ga_scene — пространственный индекс/детерминизм/бенчмарки (free `cheapseek/iceman-contributor-free`)
Файл: `3tone/rust/src/ga_scene.rs` (только этот; `lib.rs` НЕ трогай).
Аудит и развитие: детерминированный пространственный индекс (uniform grid/BVH)
для запросов `nearest_hit`/frustum/raycast с эквивалентностью brute-force,
стабильный порядок результатов при равных дистанциях, строгая валидация
NaN/Inf/лимитов/вырожденных сфер/зон, typed ошибки, бенчмарк-смоук до/после,
тесты успеха/отказов/границ/детерминизма; не ломать существующий публичный
API/тесты; zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-155 — T-038: plugin/extension API (free `cheapseek/iceman-contributor-free`)
Файлы: новый `3tone/rust/src/plugin.rs` (только; `lib.rs` НЕ трогай — владелец
добавит `pub mod plugin;` сам). Реализовать детерминированный реестр
расширений/плагинов: манифест (имя/версия/зависимости/точки расширения) с
JSON round-trip, регистрация/разрешение зависимостей в стабильном порядке,
обнаружение циклов/дублей/несовместимых версий, typed `PluginError` +
Display/Error, лимиты, безопасное изолированное API (без unsafe/динамической
загрузки кода — только регистрация Rust-замыканий/дескрипторов), тесты
успеха/отказов/границ/детерминизма; zero-deps/MSRV 1.70/без unsafe/unwrap/
panic/TODO.

## T-153 — FP-065: полировка FP Рыцаря (free `opencode/iceman-free`, ex-T-133)
Файлы: `3tone/examples/lan_demo/characters.rs`, `main.rs`,
`3tone/rust/src/third_person_camera.rs` (только эти; `render_scene.rs` не трогай).
T-133 дал рабочий FP (eye 1.86, forward 0.16, collar cap, только head/helmet/
visor скрыты). Довести: (1) аккуратный материал collar cap (ровный металл
цвета брони, без случайного UV-эмблемы), (2) лёгкий view bob/step sway камеры
в FP при ходьбе (детерминированный, от head_motion preset'а или скорости
игрока; выключаем при стоянии; не укачивать), (3) проверить, что при
взгляде вниз/вперёд/в ходьбе тело не перекрывает обзор и не видно
внутренностей, (4) обновить/добавить тесты, снять живые/overlay скриншоты
вперёд/вниз/шаг и приложить пути. Коммиты/откаты запрещены; zero-deps/MSRV
1.70; rustfmt по своим.

## T-154 — DEMO-004: исправить артефакт `dvor_u_prohoda.native.json` (free `opencode/iceman-free`, ex-T-132/T-149)
Файлы: `3tone/examples/editor/locations/dvor_u_prohoda.native.json`,
`3tone/rust/src/native_scene.rs` (при необходимости), `3tone/rust/src/environment_kit.rs`
(только если нужно для генерации). T-133 обнаружил: текущий JSON от T-149
имеет UTF-8 BOM и schema-поля `position/rotation/scale`, которые не принимает
парсер `native_scene.rs` (`scene.objects[58].position` — unknown field);
из-за этого `lan_demo`/редактор не могут загрузить локацию без ручной
регенерации. Исправить: убрать BOM, привести JSON к формату, который
выдаёт `courtyard_u_prohoda(DEFAULT_SEED).to_json_pretty()` (LF, без BOM,
актуальные поля), перегенерировать артефакт через генератор (в overlay/
изолированной сборке, если live lib занят), добавить/включить тест
`courtyard_artifact_matches_generator` + тест парсинга артефакта
`NativeScene`/`KitScene` (без unknown fields), проверить, что в JSON ровно
один `ArtbookPortal` и нет `ArtbookArch`/`north_arch_w/e`/`ruin_arch_se`,
что арки отсутствуют в коллайдерах. Коммиты/откаты запрещены; rustfmt.

## T-152 — T-004b: image.rs — ужесточение декодера PNG/BMP/TGA (free `opencode/iceman-free`)
Файл: `3tone/rust/src/image.rs` (только этот).
Аудит и усиление: строгие лимиты размеров/памяти/числа чанков/глубин,
проверка переполнений и невалидных палитр/индексов/CRC, typed ошибки на все
отказы, детерминизм, тесты успеха/отказов/границ (включая усечённые и
повреждённые данные, 1/2/4-bit PNG, палитры, граничные размеры), benchmark-
смоук декодирования; не ломать существующий публичный API/тесты; zero-deps/
MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-150 — UI-059: ui_render/ui_text — валидация, лимиты, клиппинг и тесты (free `opencode/iceman-free`)
Файлы: `3tone/rust/src/ui_render.rs`, `3tone/rust/src/ui_text.rs` (только эти).
Аудит и усиление: валидация NaN/Inf/размеров/лимитов батчей/глифов/атласа,
корректный клиппинг/scissor/stack, детерминированный порядок батчей, typed
ошибки, тесты успеха/отказов/границ и бенчмарк-смоук; не ломать
существующий публичный API/тесты; zero-deps/MSRV 1.70/без unsafe/unwrap/
panic/TODO.

## T-151 — FIX-GA: исправить компиляцию ga_field.rs после T-139 (free `opencode/nemotron-3.5-lightning-free`)
Файл: `3tone/rust/src/ga_field.rs` (только; немедленно, до новых задач).
Live `cargo check --lib` падает в `ga_field.rs`: `u32 + usize` в parallel-ветке
`for_each_tile` (строки ~1892-1896), `TileOptions` не имеет поля `callback`
(~1918, 1949), неверные типы/инкременты z/y/x (~1925-1929), несовпадение
сигнатуры `for_each_tile` (2406) и др. Приведи `TileOptions`/`for_each_tile`
в компилируемое и логически корректное состояние (детерминированный обход
тайлов, overlap, счётчики, parallel-ветка эквивалентна последовательной,
сигнатура как в вызовах/тестах), прогони `cargo check --lib` и
`cargo test --lib ga_field::` (в изолированной temp-копии при чужих ошибках),
rustfmt. Не трогай lib.rs и чужие файлы; коммиты/откаты запрещены.

## T-149 — ARTBOOK-002: доводка артбук-сцены DEMO-004 после T-132 (free `opencode/iceman-free`)
Файлы: `3tone/rust/src/environment_kit.rs`, `3tone/rust/src/native_scene.rs`,
`3tone/examples/editor/locations/dvor_u_prohoda.native.json`,
`3tone/examples/editor/location_scene.rs` (только эти).
T-132 уже убрал лишние арки (остался только `ArtbookPortal`) и сменил
палитру/свет на мягкий сумеречный (zenith [0.34,0.43,0.58], ambient
[0.38,0.36,0.34]). Довести артбук-качество до эталона `кир/окружение`:
проверить/исправить оставшиеся «неоновые» пересветы портала/факелов (glow
сдержанный, без заливки полэкрана), мощёную площадь (никаких чёрных швов-
сетки, irregular cobblestone, мягкая вариация), текстуры/палитру (тёплый
камень, кремовая штукатурка, тёмное дерево, серо-синяя черепица, sage-зелень),
плотность/группы пропсов по краям и на дальнем плане (деревья с многослойной
листвой, кусты/цветы/грибы/кристаллы, бочки/сундуки/телега/фонари/колодец с
крышей/фонтан/рынок с полосатым тентом/кузница), добавить тесты палитры/
состава/отсутствия лишних арок, перегенерировать JSON. Не трогать
`examples/lan_demo/**`; коммиты/откаты запрещены; rustfmt по своим.

## T-148 — SIM-001: particles — детерминизм/лимиты/профилирование (free `opencode/nemotron-3.5-lightning-free`)
Файл: `3tone/rust/src/particles.rs` (только этот).
Аудит и развитие CPU-системы частиц: детерминизм при фиксированном dt/seed,
строгая валидация NaN/Inf/отрицательных/огромных dt и лимитов capacity,
typed ошибки на конфигурации/эмиттерах, стабильный порядок обновления,
корректные границы жизни/переполнения (bounded ring), профилирование/счётчики
и benchmark-смоук до/после, тесты успеха/отказов/границ и детерминизма; не
ломать существующий публичный API/тесты; zero-deps/MSRV 1.70/без
unsafe/unwrap/panic/TODO.

## T-147 — ANIM-084: производительность и кэш семплирования анимаций (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/animation.rs`, `3tone/rust/src/animation_controller.rs` (только эти).
Оптимизировать горячий путь семплирования клипов/слоёв: бинарный поиск
ключей, кэш последнего семпла/индексной подсказки (без аллокаций в hot-path),
детерминированные бенчмарки до/после, проверка событий/циклов при
перемотке/реверсе, валидация NaN/лимитов, тесты эквивалентности старому
поведению (включая границы ключей, пустые треки, длительность 0); не ломать
публичный API/тесты; zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-146 — AUDIO-002: аудит/усиление audio_graph и audio_nodes (free `opencode/nemotron-3.5-lightning-free`)
Файлы: `3tone/rust/src/audio_graph.rs`, `3tone/rust/src/audio_nodes.rs` (только эти).
Провести аудит real-time safety (`AudioProcessor::process` / process_block — без
аллокаций/блокировок/panic/println), добавить валидацию NaN/Inf/лимитов
параметров/буферов, typed ошибки на offline-путях, детерминизм, тесты
успеха/отказов/границ и real-time-контрактные тесты; не ломать существующий
публичный API/тесты; zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-145 — ANIM-083: N-bone IK chain solver (FABRIK/CCD на GA-моторах) (free `cheapseek/beam-contributor`)
Файлы: новый `3tone/rust/src/ik_chain.rs` (только; `lib.rs` НЕ трогай —
владелец добавит `pub mod ik_chain;` сам, укажи в отчёте). Реализовать
production-grade решатель цепочек произвольной длины (2..=MAX_JOINTS) на
GA-моторах: FABRIK и/или CCD с ограничениями углов/скручивания, pole-vector,
end-effector tolerance/итерации, жёсткие/мягкие лимиты, typed `IkChainError`,
валидация NaN/Inf/вырожденных костей/весов, детерминизм, применение к `Pose`
(transactional), тесты успеха/отказов/границ/сходимости и бенчмарк-смоук;
совместимость с `ga_ik.rs`/`skeleton.rs` (только чтение); zero-deps/MSRV 1.70/
без unsafe/unwrap/panic/TODO.

## T-144 — PHYS-001: collision3d — sweep/капсулы/response/лимиты (free `cheapseek/beam-contributor`)
Файл: `3tone/rust/src/collision3d.rs` (только; остальные не трогай).
Провести аудит и развитие: детерминированные капсула/сфера/box sweep-тесты,
raycast с нормалями/дистанцией, resolve-penetration/response (без застревания
в углах, с стабильным порядком), валидация NaN/Inf/отрицательных размеров/
лимитов, typed ошибки, round-trip JSON при наличии, тесты успеха/отказов/
границ и бенчмарк-смоук; не ломать существующий публичный API/тесты;
zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-143 — T-033b: spatial audio — модели затухания/поглощения/панорамы и GA-инварианты (free `opencode/nemotron-3.5-lightning-free`)
Файл: `3tone/rust/src/spatial.rs` (только; остальные не трогай). Провести
аудит и развитие spatial: детерминированные модели дистанционного затухания
(linear/inverse/exponential), air absorption/occlusion-lite, панорамирование,
Doppler (проверить корректность/валидацию NaN/Inf/скоростей), GA-инварианты
позиций/направлений, лимиты/typed ошибки, тесты успеха/отказов/границ и
бенчмарк-смоук; не ломать существующий публичный API/тесты spatial.rs;
zero-deps, MSRV 1.70, без unsafe/unwrap/panic/TODO.

## T-142 — T-037: собственный shader DSL/компилятор (free `opencode/iceman-free`)
Файлы: новый `3tone/rust/src/shader_dsl.rs` (только; `lib.rs` НЕ трогай —
владелец добавит строку сам, сообщи в отчёте). Реализовать минимальный
production-grade DSL/препроцессор шейдеров в духе .asc/altona: лексер/парсер
объявлений uniform/attribute/varying/struct/функций, типы GLSL, выражения/
statements, генерация валидного GLSL 120/330, диагностика с позициями
(typed `ShaderDslError` + Display/Error), лимиты токенов/вложенности/размера,
запрет NaN/неизвестных типов/дублей, детерминизм, тесты успеха/отказов/границ,
совместимость с `shader.rs` (только чтение); zero-deps/MSRV 1.70/без
unsafe/unwrap/panic/TODO.

## T-141 — HARDEN-001: убрать production unwrap/expect и усилить валидацию (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/assets.rs`, `material.rs`, `resource.rs` (только эти).
По итогам AUDIT-001 (T-134): провести точечный аудит не-тестового кода на
`unwrap()/expect()/panic!/indexing`, заменить на typed ошибки/Result с
контекстом, добавить недостающую валидацию NaN/Inf/размеров/лимитов в
публичных конструкторах/загрузчиках (material JSON, texture/mesh assets,
resource handles), не менять успешные контракты/форматы без необходимости,
добавить тесты на отказы/границы; не ломать существующие тесты. Без unsafe,
zero-deps, MSRV 1.70; rustfmt по своим.

## T-140 — T-036: DSL/скриптовый слой графов (free `cheapseek/beam-contributor`)
Файлы: новый `3tone/rust/src/dsl.rs`, точечно `lib.rs` (только строка
`pub mod dsl;`; файл сейчас восстановлен владельцем — не сокращай/не
перезаписывай его). Реализовать детерминированный минимальный DSL для графов:
лексер/парсер выражений и команд (создание узлов из `NodeFactory`,
соединение портов, установка параметров, запуск через `Executor`, вывод
результатов), строгие лимиты токенов/глубины/размера, typed `DslError` с
позициями/Display/Error, запрет NaN/Inf/неизвестных узлов/портов, русские
подсказки в ошибках (по стилю CLI), примеры/тесты успеха/отказов/границ,
round-trip/детерминизм; zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-139 — T-052: GA-поля — тайлы/параллельная обработка/профилирование (free `opencode/nemotron-3.5-lightning-free`)
Файл: `3tone/rust/src/ga_field.rs` (только; T-126 закрыт). Добавить
детерминированную тайловую обработку `GaField` (разбиение на тайлы с
перекрытием/границами, bounded память/лимиты, опциональная параллельная
обработка через std::thread scoped с детерминированной сборкой результатов —
без unsafe и без сторонних crate, либо честный детерминированный
однопоточный tile-путь если потоков нет), профилирование (тайминги/счётчики
тайлов/семплов, benchmark-смоук), typed ошибки/валидация NaN/лимитов,
эквивалентность тайлового результата полному проходу, тесты успеха/отказов/
границ; не ломать существующий API/тесты `ga_field.rs`.

## T-138 — EDITOR-004b: интеграция rigging в UI редактора (free `cheapseek/beam-contributor`)
Файлы: `3tone/examples/editor/*.rs` (без `rust/src/*`).
T-124 добавил headless `rigging.rs`, но он не подключён к UI/инспектору. Добавить
в редактор панель/режим Rigging: выбор скелета/сустава в иерархии, rest/bind/
лимиты, назначение/покраска весов (assign/paint/normalize/max influences),
валидация, превью скиннинга на реальном `SkeletonAsset`/`MeshAsset` (через
существующие API, для скелета/меша можно использовать загрузку из native/asset
или синтетический тестовый скелет), русские подписи/ошибки, горячие клавиши/
команды, детерминизм, тесты редактора (`cargo test --example editor`); не
ломать существующие инструменты/панели/тесты; zero-deps/MSRV 1.70/без unsafe.

## T-137 — T-083: LOD-генерация мешей (QEM-симплификация) (free `cheapseek/beam-contributor`)
Файлы: новый `3tone/rust/src/lod.rs`, точечно `lib.rs` (`pub mod lod;`).
Детерминированная production-симплификация `MeshAsset` с quadric error metric:
лимиты/валидация/typed `LodError` (NaN, индексы, вырожденные грани, пустой меш,
запросы целей >= исходного), сохранение нормалей/UV/скиннинг-атрибутов или
явный отказ, цепочка LOD-уровней (`LodChain`/пороговые дистанции), метрики
ошибки/числа треугольников, round-trip/детерминизм, тесты успеха/отказов/
границ и бенчмарк-смоук; zero-deps/MSRV 1.70/без unsafe/unwrap/panic/TODO.

## T-136 — ANIM-082: layered masks/sync groups для AnimationController (free `cheapseek/iceman-contributor-free`)
Файл: `3tone/rust/src/animation_controller.rs` (только; `animation.rs` уже
закрыт T-130, `skeleton.rs` — T-116, читать можно). Добавить к слоям/NLA
детерминированные bone-mask'и (override/additive по суставам/группам, веса,
лимиты), sync-группы/фазы для синхронизации циклов (align по фазе/скорости),
события слоёв/маркеры, валидацию NaN/индексов/лимитов, typed ошибки,
round-trip JSON где уместно, тесты успеха/отказов/границ и бенчмарк-смоук;
не ломать существующий API/тесты `animation_controller.rs`.

## T-134 — AUDIT-001: аудит качества `rust/src` (read-only, free `cheapseek/beam-contributor`)
Read-only аудит всего `3tone/rust/src`: найти production-заглушки (`todo!`,
`unimplemented!`, stub-ответы вроде минимальных JSON в nodes), `unwrap()/expect`
в библиотечном коде, `unsafe` вне `platform_*.rs`, `TODO/FIXME`, дубли/мёртвые
модули, несоответствия ADR (quat/vector-центричные API, NaN/validation),
битые/недописанные тесты. Ничего не менять в репозитории; вернуть
структурированный отчёт с файлами/строками и приоритетами P0/P1/P2 (можно
сохранить отчёт в temp и приложить путь).

## T-135 — T-031: Render graph nodes Material/Camera/Scene/RenderToTexture (production-grade, free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/nodes.rs`, `3tone/rust/src/factory.rs` (и при
необходимости `runtime.rs`/`execution.rs` только если без конфликта с T-131 —
сначала проверить, что T-131 не трогает те же строки; иначе только nodes/factory).
Заменить текущие stub-ядра (`MaterialKernel`/`CameraKernel`/`SceneKernel`/
`RenderToTextureKernel` в nodes.rs, которые возвращают захардкоженный JSON и
mat4 identity) на production-реализации: типизированные порты/параметры,
валидация (NaN/Inf, размеры/лимиты, 1..=16384), детерминированные JSON-схемы
v1 с round-trip, Camera строит реальные view/projection по параметрам,
Scene валидирует объекты/свет/камеру, RenderToTexture валидирует размеры и
связывает scene/camera либо возвращает честную типизированную ошибку при
недоступности GPU-контекста; зарегистрировать 4 узла в `register_core()` (без
дублей имён, с обновлением теста количества определений), тесты успеха/отказов/
границ/детерминизма; zero-deps/MSRV 1.70/без unsafe. Прогонять
`cargo test --lib nodes::`, `factory::`.

## T-132 — ARTBOOK-001: реконструкция DEMO-004 по артбуку `кир/окружение` (free `opencode/iceman-free`)
Владелец отверг текущую сцену: «месиво из пропсов, как будто те же со старой
локации; террейн добавили, но ничего не изменилось; генерация пропсов всё ещё
Half-Life 1 / Minecraft, не соответствует артбуку окружения в `кир/`».
Обязательно изучить все `кир/окружение/*.png` и `кир/арт/*.png` (мягкий
painterly low-poly, приглушённые пастельные цвета, богатые силуэты, слоистая
листва, irregular stonework, timber-frame дома с нависающими фронтонами,
черепица, мощёная площадь без чёрной сетки, рынок с полосатым тентом, колодец,
фонтан, телега, бочки, сундуки, фонари; мягкий сумеречный/дневной свет, тёплые
фонари, без гигантских неоновых бликов и «шахматки»).
Файлы: `3tone/rust/src/environment_kit.rs`, `3tone/rust/src/native_scene.rs`,
`3tone/examples/editor/locations/dvor_u_prohoda.native.json` (генерация),
`3tone/examples/editor/location_scene.rs` (только если нужно для нового света).
1) Полностью переработать арт-дирекшн: палитра/материалы/текстуры (камень
   тёплый серо-бежевый с вариацией, штукатурка кремовая, балки тёмное дерево,
   крыши серо-синие, мох/листва sage-green, охра/терракота дерева), убрать
   чёрные швы/сетку и «tile grid»; мягкий сумеречный/облачный свет с тёплыми
   пулами от фонарей/кузницы/портала (портал — сдержанный синий акцент, не
   заливать полэкрана). Небо — мягкий градиент, без гигантской луны/неона.
2) Силуэты и плотность: деревья — ветвящиеся стволы + многослойные кластеры
   листвы (не шары/конусы); кусты/цветы/грибы/кристаллы/папоротник/плющ
   группами; стены — irregular блоки/руины с мхом; дома — фундамент/фахверк/
   нависающий фронтон/jettied этаж/окна/труба/черепица; рынок — тент, прилавок,
   товары, бочки; колодец с крышей; фонтан; телега со спицами; фонарные столбы
   с подвесными фонарями; кузница с горном/наковальней/трубой. Добавить
   передний план по краям кадра, средний (площадь) и дальний (силуэты
   крыш/башен/деревьев), сохранить открытый коридор спавн→портал и игровые
   якоря.
3) Обновить тесты (стиль/число объектов/палитра/отсутствие старых модулей/
   якоря); перегенерировать `dvor_u_prohoda.native.json`; проверить
   `cargo test --lib environment_kit::`, `native_scene::`, `--example editor`.
   Не трогать `examples/lan_demo/**` (T-123A/T-123B) и другие rust/src;
   коммиты/откаты запрещены; rustfmt по своим.

## T-133 — FP-064: исправить вид от первого лица (free `opencode/iceman-free`, ex-T-123A)
Владелец: «смотрим на желудок» (скриншот FP вниз показывает внутренности
торса/камеру внутри тела). Требование: нормальный FP Рыцаря — торс, руки, ноги
видны снаружи; камера в голове/глазах привязана к телу; нельзя смотреть внутрь
меша; без «камеры на макушке» и отвязанных offset'ов.
Файлы: `3tone/examples/lan_demo/characters.rs`, `main.rs`, `location.rs`,
`3tone/rust/src/third_person_camera.rs` (и при необходимости
`examples/lan_demo/render_scene.rs` только в части прохода тела FP, согласовать
с T-123B — лучше не трогать его, а сделать в characters/main).
Сделать: eye height по реальной позиции глаз в скелете (≈1.70–1.76 м, не 1.86
на макушке), небольшой forward offset в плоскости лица (0.05–0.12, ограничение
preset'а обновить при необходимости), скрывать в FP только head/helmet/visor
(не торс/плечи/руки/ноги/шею), закрыть шейное отверстие (collar cap/neck plug
в цвет брони) и/или включить backface culling для тела в FP-проходе, чтобы
изнутри меша ничего не просвечивало; при взгляде вниз должны быть видны
нагрудник/торс сверху-снаружи, руки и ноги, без «желудка»/пещеры. Проверить
тестами и живым GL-скриншотом вниз/вперёд/F3 после сборки.

## T-131 — T-035b: process-sandbox/вытесняющие таймауты kernel'ов (free `opencode/nemotron-3.5-lightning-free`)
Файлы: `3tone/rust/src/execution.rs` (при необходимости точечно
`platform_*.rs` для реального процесса/таймера, без unsafe вне platform).
Развить T-109/T-035a: контракт/интерфейс вынесения kernel в отдельный
процесс или изолированный исполнитель с вытесняющим таймаутом/отменой,
typed Timeout/Cancelled/SandboxError, лимиты, детерминированные тесты
(без зависимости от реального времени/планировщика), graceful fallback на
кооперативный one-process путь, документация границ; не ломать
существующие API/тесты `execution.rs`; см. T-035/T-035a и Agents.md.

## T-130 — T-080: Retargeting + сжатие анимационных клипов (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/animation.rs` (только; `animation_controller.rs` —
T-122 уже закрыт, можно только читать).
Реализовать socket/имя-маппинг retargeting (SkeletonAsset/AnimationClip,
rest/scale/hips-смещение, typed ошибки/лимиты/NaN) и детерминированное
offline-сжатие клипов (квантование/редукция ключей с контролем ошибки и
лимитами), round-trip/parity-тесты, бенчмарки; совместимость существующего
API `animation.rs`; см. `docs/ANIMATION_RESEARCH.md` §4.7–4.8/§7.2.

## T-129 — T-010: CLI bake / инспектор графа / упаковка (free `opencode/iceman-free`)
Файлы: `3tone/rust/src/main.rs`, `3tone/rust/src/baking.rs` (без других).
Реализовать детерминированную CLI-команду `bake` (и/или инспектор графа/
упаковку по ADR-010): вход native/OBJ/asset-конфиг, валидация/лимиты/typed
ошибки, детерминированный выход 3PAK/отчёт, `--help`/локальные подсказки на
русском, тесты CLI успеха/отказов; не ломать существующие команды/тесты
`main.rs`/`baking.rs`; см. `docs/ARCHITECTURE.md`, ADR-010, TASKS T-010.

## T-128 — NET-004: лобби/сессия/loopback/симулятор сети (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/net.rs`, `3tone/rust/src/net_sim.rs` (без примеров/доков).
Лобби/сессия/приглашения/выбор слота (Knight/Kitten), ready/start,
loopback-интеграция с WORLD/mechanisms (совместимо с T-120), детерминированный
симулятор задержки/потерь/джиттера/дубликатов для тестов, reconnect/таймауты/
лимиты, typed ошибки, тесты успеха/отказов/потерь/повторов; см.
`docs/FLAGSHIP_KNIGHTS_KITTENS.md` §3.1 и `docs/NetIdea.txt` (чтение).

## T-127 — T-077: Morph targets CPU+GPU (free `cheapseek/iceman-contributor-free`)
Файлы: новый `3tone/rust/src/morph.rs`, `skinning.rs`, `render.rs`,
`platform_gl.rs`, `shader.rs`, `headless.rs`, точечно `lib.rs` (только
`pub mod morph;`). `skeleton.rs` не трогай (T-116), `anim*` не трогай (T-122).
Реализовать `MorphAsset` sparse/dense с лимитами/валидацией/JSON/round-trip,
веса morph в `Pose`/инстансе и morph ДО skinning (CPU reference + GPU путь/
fallback, parity, typed ошибки, детерминизм, тесты успеха/отказов);
совместимость существующих API/тестов; см. `docs/ANIMATION_RESEARCH.md` §1.4/§7.2.

## T-126 — T-097: типизированная геометрическая объектная модель (free `opencode/iceman-free`)
Файлы: `3tone/rust/src/ga_field.rs` (только; `ga_operators.rs` уже закрыт T-117).
Типизированная геометрическая объектная модель: сигнатура/алгебра/грады/
семантика (Point/Line/Plane/Sphere/Motor/Field), единицы/системы координат,
явные конверсии вместо `with_role`-магии, совместимость с `GaValue`/
`GaField`/операторами T-117, typed ошибки/валидация/JSON/round-trip,
тесты успеха/отказов/границ; см. `docs/GA_ARCHITECTURE_REVIEW.md` и
`docs/GA_DIRECTIONS.md`.

## T-125 — T-092: GA light-probes/световые поля (free `opencode/iceman-free`)
Файлы: `3tone/rust/src/ga_lighting.rs` (только; без других файлов).
Реализовать irradiance/light-probe/ambient как GA-поля/семплы с
Motor/rotor-преобразованием, сравнение с SH/октаэдральными/матричными
оракулами, typed ошибки/лимиты/NaN, детерминизм, тесты и бенчмарки;
совместимость существующего API `ga_lighting.rs`; см. `docs/GA_DIRECTIONS.md`
§3.9.

## T-124 — EDITOR-004: Rigging в редакторе (free `cheapseek/beam-contributor`)
Файлы: `3tone/examples/editor/*.rs` (app/model/scene/lang/location и т.п.;
`rust/src/skeleton.rs` не трогай — T-116).
Добавить в редактор rigging-режим: выбор скелета/сустава, иерархия/rest/bind/
лимиты, назначение/редактирование весов (assign/paint/normalize/max
influences), валидация скелета/весов, превью скиннинга; русская локализация,
лимиты/typed ошибки, детерминизм, тесты редактора (`cargo test --example editor`),
не ломать существующие инструменты/тесты; см. `docs/EDITOR_TOOLING.md`
(EDITOR-004) и `docs/tasks/EDITOR-001-universal-editor.md`.

## T-123 — DEMO-004: интеграция реконструкции T-102A (A: paid DeepSeek, B: cheapseek Beam)
T-102A завершил реконструкцию (104 объекта, Terrain v2 128×128/72×64 с paths,
ночное небо/свет, 14 artbook-модулей, новые MARKET_POS/FORGE_POS/TORCHES).
- **T-123A (paid `deepseek/deepseek-flash`)**: файлы `examples/lan_demo/main.rs`,
  `location.rs`, `characters.rs`, `hud.rs`, `ga_vision.rs`, `net.rs`, `net_sim.rs`,
  `third_person_camera.rs`. Синхронизировать коллайдеры/CGA-цели/GA Vision/
  ground query с новой сценой (убрать коллайдеры старых высоких стен/коробки,
  добавить новые стены/арки/террасы/тропы/дальние объекты, новые позиции
  рынка/кузницы/факелов), сохранить игровые якоря (портал/бассейн/ворота/
  рычаг/колокол/руны/нора/засов/лаз); FP Рыцаря по требованию владельца:
  торс/руки/ноги видны, камера в голове/глазах привязана к телу, без
  отвязанного offset; проверить `cargo test --example lan_demo`, живой GL и
  скриншоты FP вниз/вперёд/F3.
- **T-123B (cheapseek `beam-contributor`)**: файлы `examples/lan_demo/render_scene.rs`,
  `gfx.rs`, `fx.rs`, `textures.rs`. Подключить новые материалы/текстуры
  128/256, `terrain.paths`, новые artbook-модули, ночное небо/луну как
  отдельный unlit-подобный проход (как в `editor/location_scene.rs`: небо
  рисуется до/с ярким ambient, затем ночной `SetLighting` сцены; иначе небо
  станет слишком тёмным), проверить отсутствие блочности/артефактов, лучи
  отражения/тени; `cargo test --example lan_demo`, скриншоты.
- Не трогать `examples/editor/**`, `environment_kit.rs`, `native_scene.rs` —
  они принадлежат T-102A; коммиты/ветки/откаты запрещены; проверки на GNU
  с `RUSTFLAGS=--sysroot C:\Users\CD86~1\.rustup\toolchains\stable-x86_64-pc-windows-gnu`,
  target-dir ASCII; rustfmt по своим.

## T-121 — UI-061: FP-HUD Рыцаря (free `cheapseek/beam-contributor`)
Файлы: `3tone/rust/src/ui_hud.rs`, `3tone/rust/src/ui_hud_anim.rs` (без других).
Добавить FP-HUD-элементы: маркер напарника/компас/миникарта (проекция мировых
точек/целей), индикаторы состояния/подсказок/боя без третьего лица; typed
валидация/лимиты, детерминизм, русские подписи по умолчанию, тесты
успеха/отказов/границ; не ломать существующие HUD API/тесты.

## T-122 — EDITOR-010 core: animation controller state machine/root motion (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/animation_controller.rs`, `3tone/rust/src/animation.rs`.
Расширить `AnimationController`: слои/веса/NLA/blend, state machine переходы
с условиями/событиями/кроссфейдом, root motion extraction/apply, события
клипа, детерминизм/лимиты/typed ошибки, тесты успеха/отказов/границ;
совместимость существующих API/тестов.

## T-120 — NET-003: репликация мира/механизмов/действий (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/net.rs`, `3tone/rust/src/net_sim.rs` (без примеров/доков).
Расширить хост-авторитетную репликацию: world/mechanisms/runes/lever/gate/
portal/latch/health/animation state, совместные действия ready/commit/attach,
события/квитанции/повторы, reconnect/desync-защита; строгий протокол с
версией/лимитами/валидацией/обратной совместимостью существующих тестов,
детерминированные тесты успеха/отказов/потерь/дубликатов; см.
`docs/FLAGSHIP_KNIGHTS_KITTENS.md` §3.1 и `docs/NetIdea.txt` (только чтение).

## T-115 — T-085 блейд-проекции/оптимизация PGA3D (free `cheapseek/iceman-contributor-free`)
Файлы: `3tone/rust/src/ga.rs`, `3tone/rust/src/ga_precomputed.rs` (без `cga.rs` —
его ведёт T-114; CGA3D-часть описать/оставить через существующие публичные
API без правки cga.rs).
Реализовать специализированные разреженные формулы/блейд-проекции для
PGA3D: `Motor::compose`/`inverse`/`apply_point`/`apply_plane`,
`Pga3d::geometric_product`/`wedge`/`left_contraction`/`sandwich` (или
документированный набор), с parity против общего/плотного пути (допуск
1e-4/1e-5), бенчмарками до/после и лимитами/NaN/Inf/вырожденными случаями;
не менять внешние контракты/результаты существующих API; тесты в модулях.

