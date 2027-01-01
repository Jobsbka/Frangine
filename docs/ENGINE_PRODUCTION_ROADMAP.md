# 3Tone — план production-grade развития движка/редактора/систем

Статус: 31.12.2026, после официального снятия DEMO-004 с разработки. Дальше
развиваем только движок, редактор/инструменты и системы. Владелец отвечает за
соответствие кода требованиям продукта, принимает/отклоняет результат и ведёт
приоритеты; код пишут субагенты (не более 1 платного слота одновременно).

## 1. Незыблемые инварианты (Agents.md + продукт)

- zero-deps, `std`-only; MSRV 1.70, edition 2021;
- safe core; `unsafe` только в `platform_*.rs`, ошибки через typed enum;
- real-time safety (`AudioProcessor::process`, `AudioGraph::process_block` и
  игровые hot-path без аллокаций/блокировок/panic/println);
- детерминизм: стабильный порядок, no time/thread-dependent тесты;
- публичные контракты: `enum` ошибок + `Display` + `Error`; NaN/Inf/лимиты/
  переполнения валидируются на границах;
- сериализация — только через собственный строгий `json.rs`, версии схем;
- никаких production-заглушек/fake-success/TODO/unimplemented; тесты на успех,
  отказ и границы; бенчмарк-смоук для горячих путей;
- demo-задачи не планируются; `examples/lan_demo` — архивный WIP, не цель.

## 2. Definition of Done для движковой задачи

1. Код в разрешённых файлах, без чужих правок/откатов, rustfmt по своим.
2. Публичный API задокументирован (контракт/инварианты/ошибки/лимиты).
3. Тесты: успех, типизированные отказы, границы, детерминизм; для hot-path —
   отсутствие аллокаций/блокировок и бенчмарк-смоук.
4. `cargo test --lib`, `cargo test --examples` (для затронутых), `rustfmt
   --check`, clippy `-D warnings`, MSRV 1.70 check — зелёные либо явно
   зафиксирован внешний блокер (который владелец заводит отдельной задачей).
5. Отчёт по Agents.md с фактическими командами и результатами.

## 3. Целевые подсистемы и приоритеты (уровень Godot+ / курс на UE-Unity)

### P0 — фундамент качества и предсказуемости
- **Rustfmt/Clippy/test debt** (T-185, T-186): ноль дрейфа форматирования,
  ноль production `unwrap/expect/panic` в новых/затронутых модулях, `clippy
  -D warnings` по `--all-targets`, зелёный `cargo test --all-targets`.
- **Dialogue contract** (T-187): циклы диалогов — легальный продукт-кейс
  (ограничивать глубиной/шагами), недостижимые узлы — ошибка валидации;
  реализовать без stub-функций и ломающих изменений.
- **Error/validation policy** по всем публичным API: единый аудит границ
  (NaN/Inf/лимиты/переполнения), typed ошибки, транзакционность.

### P1 — рендер и GPU-слой
- REND-009 (T-179): кэш GL-программ/uniform-локаций, hot-reload с
  инвалидацией, bounded-лимиты, fallback-пути.
- Шейдерный DSL (T-142) — расширить до production-покрытия типов/функций;
  валидация/рефлексия GLSL 120/330; тесты компиляции на реальном GL.
- Render graph/runtime (T-135/T-156): deterministic execution, индексы
  сцены, тени/освещение/постобработка с лимитами и fallback.

### P1 — ассеты, сцены, импорт/экспорт
- 3PAK/LZ (T-103), image API (T-152/T-159), OBJ (T-158), FBX (T-105/T-111).
- Native scene/asset схемы: строгие версии, round-trip, hot-reload,
  валидаторы CLI (TOOL-001/T-184), bake/inspect (T-129).
- AssetManager: кэш/вытеснение/потокобезопасность/лимиты.

### P1 — анимация, риггинг, IK, физика
- AnimationController/NLA/события (T-122/T-136/T-147/T-176), retarget/
  compression (T-130), morph targets (T-127), IK (T-108/T-116/T-145),
  LOD (T-137).
- PHYS-002 (T-181): bounded детерминированный солвер тел/контактов/
  ограничений с typed ошибками и бенчмарками.

### P1 — редактор и инструменты
- EDITOR-005 (T-180): единый CommandHistory/undo-redo для всех инструментов
  редактора, транзакционность, batch-группировка, bounded-лимиты.
- Rigging (T-124/T-138), mesh edit (T-118), node editor/dock/ui core
  (T-150/T-162/T-168/T-174), русская локализация по умолчанию.

### P2 — аудио, платформа, сеть
- AUDIO-004 (T-182): шины/сабмиксы, real-time safety, пресеты.
- PLAT-001 (T-183): таймеры/часы/sleep с границами.
- NET-003/004 (T-120/T-128): хост-авторитетная репликация, лобби,
  детерминированный симулятор сети; интеграция в runtime без demo-слоя.

## 2.1 Матрица зрелости подсистем (оценка владельца на 31.12.2026)

| Подсистема | Есть сейчас | Основной GAP до Godot+/UE-курса | Задачи |
| --- | --- | --- | --- |
| Ядро графа/execution | JSON, Graph, Executor seq/parallel, типы, конверсии, DSL, sandbox/timeouts | профилирование/масштабирование, hot-reload графов | T-140, T-131, T-179 |
| Рендер GL | lit/шейдеры, MaterialDesc, DQ skinning, planar reflection, UI batch, кэш-скоуп | кэш программ/локаций, render graph passes, тени/постобработка, GL-тесты на драйвере | T-179, T-188 |
| Сцены/ассеты | native scene/asset v1, 3PAK+LZ, image PNG 1/2/4/8, OBJ, FBX perf, bake/inspect CLI | импорт-пайплайн/зависимости/валидаторы, hot-reload, стриминг | T-184, T-185 |
| Анимация/риг | skeleton/skinning/morph/IK/retarget/compression/NLA/sync | IK chain (T-145), animation LOD/кэш, skinning limits | T-145, T-180 |
| Физика/коллизии | collision3d, CGA-зоны/триггеры/коллайдеры, character controller | динамические тела/ограничения, sweep-тесты | T-144, T-181 |
| Аудио | AudioGraph, микшер, пресеты, WAV, spatial GA, bridge | шины/сабмиксы, device-loss, real-time тесты | T-182 |
| Сеть | NET-001..004, репликация/лобби/симулятор сети | runtime-интеграция, reconnect-прогресс | T-120/T-128 (review) |
| Редактор | dock/ui/node_editor/mesh_edit/rigging | единый CommandHistory, play-in-editor, валидаторы | T-180, T-184 |
| UI | ui_core/ui_text/ui_render/ui_hud/ui_hud_anim/FP-HUD | production unwrap-аудит, accessibility/локализация | T-186 |
| Платформа | Win32/WGL/WASAPI, X11/GLX/ALSA, fullscreen WIP | ревью fullscreen/DPI, таймеры/часы | T-188, T-183 |

## 3.1 Текущее состояние гейтов (31.12.2026, после T-178)

- `cargo test --lib`: **1790 passed, 0 failed, 5 ignored** — зелёный (T-187,
  T-188, T-179, T-181, T-184, T-186, T-182, T-183, T-190, T-191, T-145,
  T-171 приняты; +138 тестов платформы/рендера/GL-кэша/физики/CLI-
  валидаторов/hardening/аудио-шин/таймеров/IK/cga_deform; T-191 X11 Linux
  не компилировался — риск); `cargo test --bins` — 12 passed.
- T-185 (fmt/clippy/MSRV cleanup) **принята 19:48**: `cargo fmt --check` —
  0 hunks; `cargo clippy --all-targets -- -D warnings` — 0 errors/0 warnings;
  `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets` — exit 0.
- T-189 (DOC-001) выполнена владельцем: обновлены `Owner_Agent.md` §7,
  `docs/ROADMAP.md`, `docs/ARCHITECTURE.md`, этот roadmap.
- T-190 (DOC-002) принята 21:57: `RUSTDOCFLAGS=-D warnings cargo doc --no-deps`
  — 0 warnings; `-W missing_docs` по lib — 0; задокументировано 2648
  публичных элементов в 69 файлах (только доки/ссылки).
- `cargo test --examples`: arena_demo 11, editor **70**, iso_rpg 43, lan_demo
  48 — зелёные (T-180 принята).
- `cargo fmt --check`: **0 diff hunks** (было 22 hunk'а в 11 файлах) —
  зелёный по итогам работы T-185.
- `cargo clippy --all-targets -- -D warnings`: **0 errors/0 warnings** — зелёный
  после T-185 (было 185 ошибок).
- MSRV 1.70 `check --all-targets`: **exit 0** после T-185 (были
  `image.rs:974` `int_roundings` и `main.rs:914` тест CLI).
- `cargo doc --no-deps` (аудит 19:35): 0 errors, 22 warnings (битые ссылки) →
  T-190 DOC-002.
- Цель до приёмки движкового среза: все три гейта зелёные; demo-файлы
  (`examples/lan_demo/**`) в приёмку движка не входят.

## 3.1.1 Финальный срез смены 31.12.2026 (22:30)

- `cargo fmt --check` exit 0; `cargo clippy --all-targets -- -D warnings`
  exit 0; `cargo test --lib` — **1790 passed, 0 failed, 5 ignored**;
  `cargo test --bins` — 12; `cargo test --examples` — 11/70/43/48;
  `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps` — 0 warnings;
  `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets` — exit 0.
- Реальные smoke (после T-192 REND-010 hotfix, 22:36): `native-render-check`
  — exit 0 (центр 64/255/64, угол 5/5/13, offscreen ok); `headless-smoke-no-audio
  5` и `native-smoke-no-audio 5` — exit 0. T-192 принята: возвращён
  `GL_NEAREST` в `upload_texture` (UI-атлас оставлен `GL_LINEAR`).
- Приняты: T-178, T-187, T-185, T-188, T-179, T-180, T-181, T-184, T-186,
  T-182, T-183, T-190, T-191, T-145, T-171, T-105, T-189 (owner docs).
- 01.01.2027 (после синхронизации со сменой 31 на другой машине):
  `T-144` принята — `collision3d.rs` получил GJK conservative-advancement
  sweep без туннелирования и детерминированный `resolve_penetration`
  (shape + world, MTD для всех пар, лимиты/итерации/стабильный порядок);
  +17 тестов (30 в модуле), lib 1807, bins 12, examples 11/70/43/48;
  fmt/clippy --all-targets/MSRV 1.70/rustdoc — зелёные (clippy-фикс под
  1.95 в `65c63a2`). `docs/shifts/2026-01-01.md`.
- Открыто: Linux-проверка X11-веток T-191/T-183,
  native-smoke/render-check на живом GL для T-179, снятие `dead_code` allow
  в `examples/editor` после подключения панелей; T-120/T-128 (review) —
  дальнейшее развитие сети/runtime.

## 3.2 Ближайший спринт (после T-187)

1. **T-185a** — `cargo fmt --check` = 0 по `rust/src`; исправить MSRV
   `image.rs:974` (`int_roundings`) и повторить MSRV check.
2. **T-185b** — `cargo clippy --all-targets -- -D warnings` = 0: батчами по
   файлам (animation/animation_controller; net/net_sim; platform_gl/shader;
   mesh_edit; nodes/factory/dsl/ga_field/ga_operators/ga_scene; morph/lod/
   audio_asset/audio_bridge/image/fbx/ga_ik/ui_*; examples). Без изменения
   поведения, `#[ignore]` с причиной, мёртвый код удалить/использовать/
   документировать.
3. **T-179 REND-009** — кэш GL-программ/uniform-локаций и безопасный
   hot-reload (после зелёных гейтов).
4. **T-180 EDITOR-005** — единый CommandHistory/undo-redo редактора.
5. **T-181 PHYS-002** — детерминированный bounded-солвер тел/ограничений.
6. **T-186 HARDEN-002** — `headless::BindingError` Display/Error + ревизия
   3 invariant-expect (исправленный аудит 20:05: production
   unwrap/expect/panic в UI/GA = 0; прежние цифры были ложными из-за
   `split_once("#[cfg(test)]")` в тесте `ui_hud_anim.rs`).
7. **T-188 PLAT-002** — независимое ревью/доработка WIP платформы
   (fullscreen/DPI/F11/framebuffer_size/UI scissor).
8. **T-184 TOOL-001** — CLI validate-scene/lint-native.
9. **T-190 DOC-002** — rustdoc публичного API движковых модулей (батчи).

Критерий приёмки спринта: все гейты из §3.1 зелёные, ни одной
production-заглушки/fake-success, отчёты субагентов с фактическими командами.

## 4. Процесс владельца

- Владелец ставит задачи по приоритету, ревьюит diff, запускает гейты,
  принимает/отклоняет, ведёт `docs/TASKS.md` и `docs/shifts/`.
- Если субагент вернул неполный/некорректный результат — задача возвращается
  с конкретными пунктами; заглушки/fake-success не принимаются.
- Если владелец сам внёс правку кода при разборе инцидента — она фиксируется
  как WIP и передаётся на независимое ревью/доработку субагенту.
- Коммиты — только после приёмки; WIP не откатывается без явной команды
  владельца продукта.
