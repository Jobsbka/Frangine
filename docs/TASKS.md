# 3Tone — бэклог и текущие задачи

Владелец: Owner Agent. Обновлять при каждом принятом инкременте.
Статусы: `todo` | `in-progress` | `review` | `done` | `blocked`.

## Волна 1 — немедленно / следующая смена

| ID | Задача | Приоритет | Статус | ТЗ | Примечание |
| --- | --- | --- | --- | --- | --- |
| T-000 | Приёмка и фиксация среза `audio_graph` + `SpatialProcessor` | P0 | done | `docs/tasks/T-000-audio-graph.md` | Принято 29.12.2026: убрано предупреждение clippy, обновлены CHANGELOG/README/RUST_MIGRATION, гейты зелёные |
| T-001 | Аудио IO-процессоры: WAV-клип источник + реалтайм-контракт, микшер | P0 | done | `docs/tasks/T-001-audio-io.md` | Принято 29.12.2026: субагент реализовал `AudioClipSource` и `MixerProcessor`, гейты зелёные |
| T-002 | Мостик core Graph ↔ AudioGraph и звуковые узлы (генераторы/фильтры/микшер/spatial) | P1 | done | `docs/tasks/T-016-audio-bridge.md` | Реализовано как T-016 (линейные цепочки; микшер в bridge пока не поддержан) |
| T-003 | Сериализация аудио-графа/пресетов + golden-тесты | P1 | done | `docs/tasks/T-003-audio-preset.md` | Принято 29.12.2026: `AudioPreset`/`AudioStage`, JSON, build; 12 тестов |
| T-013 | Сериализация сцены (Scene JSON) | P1 | done | `docs/tasks/T-013-scene-json.md` | Принято локально 29.12.2026 |
| T-014 | CLI импорта/упаковки ассетов (import-texture/mesh, pack, inspect-pack) | P1 | done | `docs/tasks/T-014-cli-assets.md` | Принято локально 29.12.2026, 5 CLI-тестов |
| T-015 | CLI аудио-пресетов (render-audio, validate-audio-preset) | P1 | done | `docs/tasks/T-015-cli-audio.md` | Принято локально 29.12.2026, 6 CLI-тестов |
| T-016 | Мостик core Graph → AudioGraph | P1 | done | `docs/tasks/T-016-audio-bridge.md` | Принято локально 29.12.2026, 4 теста |
| T-017 | Шейдерный слой: GLSL-программы, валидация, рефлексия, библиотека | P1 | done | `docs/tasks/T-017-shader-layer.md` | Принято 29.12.2026: `shader.rs`, 11 тестов |
| T-018 | UI-лейаут и рендер текста | P2 | done | `docs/tasks/T-018-ui-text.md` | Принято локально 29.12.2026, 3 теста |
| T-019 | Экспорт PNG и CLI export-texture | P2 | done | `docs/tasks/T-019-png-export.md` | Принято локально 29.12.2026, тесты image/bin |
| T-020 | CLI распаковки 3PAK (unpack) | P2 | done | `docs/tasks/T-020-pack-unpack.md` | Принято локально 29.12.2026, 6 CLI-тестов |
| T-021 | Процедурная текстура шума (NoiseTexture) | P2 | done | `docs/tasks/T-021-noise-texture.md` | Принято локально 29.12.2026, 17 тестов nodes |
| T-022 | Валидация и запись RenderScene в CommandBuffer | P1 | done | `docs/tasks/T-022-render-scene-record.md` | Принято локально 29.12.2026, 4 теста render |
| T-023 | Атлас глифов шрифта (FontAtlas) | P2 | done | `docs/tasks/T-023-font-atlas.md` | Принято локально 29.12.2026, 4 теста font |
| T-024 | Шейдерный путь в GL-рендерере с fallback | P1 | done | `docs/tasks/T-024-gl-shader-path.md` | Принято + native GL 02:40 ok (native-smoke/render-check; fallback не понадобился) |
| T-027 | PNG 1/2/4-bit palette/gray | P1 | done | `docs/tasks/T-027-png-lowbit.md` | Принято локально 29.12.2026; реальный 4-bit PNG импортируется |
| T-025 | Валидация команд CommandBuffer | P2 | done | `docs/tasks/T-025-command-validation.md` | Принято локально 29.12.2026 |
| T-026 | Fix PNG dynamic Huffman + проверка на реальных PNG | P0 | done | `docs/tasks/T-026-png-dynamic-fix.md` | Bugfix 29.12.2026: реальные PNG декодируются; 10 тестов image |
| T-004 | Декодер изображений (PNG/BMP/TGA) → `TextureAsset` | P1 | done | `docs/tasks/T-004-image-decode.md` | Принято 29.12.2026: `image.rs`, `AssetManager::load_texture_image`, тесты, гейты зелёные |
| T-005 | Импорт мешей (OBJ) → `MeshAsset` v2 | P1 | done | `docs/tasks/T-005-obj-import.md` | Принято 29.12.2026: `MeshAsset::from_obj`, `AssetManager::load_mesh_obj`, тесты |
| T-006 | Шрифты: TTF-парсер + растеризация глифов/текстовых текстур | P2 | done | `docs/tasks/T-006-font.md` | Реализовано владельцем: `font.rs`, тесты включая arial.ttf |
| T-007 | Шейдерный рендер: замена fixed-function, материалы/параметры | P1 | todo | — | Крупная, разбить на подзадачи |
| T-011 | Контентные узлы: CheckerTexture, TextTexture, AssetNode image/obj | P1 | done | `docs/tasks/T-007-content-kernels.md` | Принято локально 29.12.2026 |
| T-012 | Формат упаковки ассетов 3PAK | P1 | done | `docs/tasks/T-008-pack-format.md` | Принято локально 29.12.2026 |
| T-008 | macOS-адаптер платформы (Cocoa/Metal или GL) | P2 | todo | — | Сейчас stub |
| T-009 | Лицензия/документация: проприетарный статус, ревизия THIRD_PARTY | P1 | todo | — | Требует решения владельца; не делать частично |
| T-010 | Редактор/тулинг: CLI bake, инспектор графа, упаковка | P2 | todo | — | ADR-010 |
| T-028 | Мостик AudioMixer в audio_bridge | P1 | done | `docs/tasks/T-028-audio-mixer-bridge.md` | Принято 29.12.2026 после ревью-доработки; 8 тестов audio_bridge |
| T-040 | GA ядро: PGA3D + базовые сигнатуры, моторы, конверсии | P0 | done | `docs/tasks/T-040-ga-core.md` | Принято 29.12.2026; 15 тестов ga, 31 pub API |
| T-041 | GA-узлы графа и Value (ConstantMultivector/GeometricProduct/Wedge/VersorTransform/ConstructMotor/Slerp/TransformPoint) | P0 | done | `docs/tasks/T-041-ga-nodes.md` | Принято 29.12.2026: 12 GA-ядер, Value/JSON, 191 lib-тестов |
| T-042 | Централизовать GA в spatial (моторы/позиции/ориентации), Doppler/скорость звука | P0 | done | \docs/tasks/T-042-spatial-doppler.md\ | Принято 30.12.2026; Doppler-фактор/скорость звука на GA, 21 тест spatial, 286 lib-тестов |
| T-043 | Границы math.rs ↔ GA: документированные конверсии/адаптеры, тесты эквивалентности; запрет новых quaternion/vector-центричных API | P0 | done | `docs/tasks/T-043-ga-boundary.md` | Принято 29.12.2026; 196 lib-тестов |
| T-044 | Миграция сцены/камеры/мешей/света/анимации на GA (моторы/точки/плоскости) с GPU-границей | P0 | in-progress | `docs/tasks/T-044-ga-scene-camera.md` | Декомпозиция: T-044a camera; см. T-044a |
| T-044a | Камера на GA (Motor-поза), view — граница для backend | P0 | done | `docs/tasks/T-044a-camera-ga.md` | Принято 30.12.2026; 10 тестов render, 206 lib-тестов |
| T-044b | Renderable/RenderScene на GA-моторах (Mat4 — граница GPU) | P0 | done | `docs/tasks/T-044b-renderable-ga.md` | Принято 30.12.2026; 210 lib-тестов |
| T-044c | Геометрические преобразования мешей через GA-моторы (точки/нормали) | P0 | done | `docs/tasks/T-044c-mesh-ga-transform.md` | Принято 30.12.2026; 219 lib-тестов |
| T-045 | Миграция звука/пространственных формул на GA (позы, направления, затухание, панорама) | P0 | done | `docs/tasks/T-045-ga-audio.md` | Принято 29.12.2026; spatial на моторах, 11 тестов, 200 lib-тестов |
| T-046 | GA в DSL/редакторе/узлах (мультивекторы как первоклассные значения) | P1 | todo | — | ADR-011 п.5 |
| T-047 | GA-объектная алгебра: GaValue/GaField/GaOperator, доменные роли, сериализация; ADR-013 | P0 | done | `docs/tasks/T-047a-ga-value-field.md` | Принято 30.12.2026 (T-047a): GaValue/JSON, GaField, GaOperator/MotorOperator, 28 тестов, 314 lib-тестов; GaField-JSON/поля-в-Value — T-051 |
| T-048 | CPU PoC «звук × меш пространства»: GA-поля и кросс-доменный оператор + тесты инвариантов | P0 | done | `docs/tasks/T-048-ga-acoustics.md` | Принято 30.12.2026; `ga_acoustics.rs`, 18 тестов, 237 lib-тестов |
| T-049 | Свет × геометрия/материал: GA-оператор освещения (CPU + граница shader) | P1 | done | `docs/tasks/T-049-ga-lighting.md` | Принято 30.12.2026; `ga_lighting.rs`, 18 тестов, 263 lib-тестов |
| T-051 | GA-поля в узлах/Value/сериализации и редакторе (Value::GaValue/GaField, kernels — T-051a; редактор — T-046) | P1 | done | `docs/GA_OBJECT_ALGEBRA.md` | Связано с T-041/T-046 |
| T-052 | GA-поля: тайлы/параллельная обработка/профилирование/GPU-граница | P2 | todo | `docs/GA_OBJECT_ALGEBRA.md` | После T-047/T-048 |
| UI-050 | `ui_core`: UiInput/UiId/UiMemory/темы/DrawList+UiBatch/SideEffects/input routing/clip-стек; headless-тесты | P0 | done | `docs/tasks/UI-050-ui-core.md`, `docs/tasks/UI-050b-ui-core-review-fixes.md` | Принято 30.12.2026: ветка Arena 346d369 + ревью-фиксы UI-050b; 28 тестов ui_core, 391 lib-тест |
| DEMO-002 | Играбельное 3D-демо с главным меню (настоящий UI на ui_core/ui_text/ui_render, 3D-механика, меню Play/Controls/Quit, победа/поражение/рестарт) | P0 | done | `docs/DEMOS.md`, `docs/tasks/DEMO-002a-arena-logic.md`, `docs/tasks/DEMO-002b-arena-example.md` | Принято 30.12.2026: `examples/arena_demo.rs` + `arena_demo.rs`; ручной прогон/скриншоты; 492 lib-теста |
| UI-051..057 | Текст UI, ui_immediate, dock, ui_render, ui_hud, HUD animation, node_editor | P0/P1 | done | `docs/tasks/UI-051-057-plan.md` | 30.12.2026: UI-051a/b, UI-052, UI-053 (модель), UI-054a/b, UI-055, UI-056, UI-057 приняты; UI-053b отрисовка dock — todo |
| UI-051 | Текст для UI: FontAtlas/layout_text → глифовые квады, TextShaper facade, DPI | P0 | done | `docs/tasks/UI-051a-ui-text-quads.md`, `docs/tasks/UI-051b-ui-text-drawlist.md` | Принято 30.12.2026; `ui_text.rs` (квады/DPI + push_shaped_text/атласы в UiDrawList), 21 тест |
| T-051a | Кернинг шрифта: парсер `kern` format 0 + учёт в `ui::layout_text`/`render_text` | P1 | done | `docs/tasks/T-051a-font-kerning.md` | Принято 30.12.2026; 245 lib-тестов |
| UI-052 | `ui_immediate`: Context/Ui/Memory, базовые виджеты, фокус/клики/drag | P0 | done | `docs/tasks/UI-052-ui-immediate.md` | Принято 30.12.2026; `ui_immediate.rs`, 22 теста, 433 lib-теста |
| UI-053 | `dock`: split-дерево PanelId, tabs, floating, drag/resize/close, JSON persistence | P1 | done | `docs/tasks/UI-053-dock.md` | Модель dock принята 30.12.2026 (27 тестов); drag/отрисовка — UI-053b |
| UI-053b | Dock UI: отрисовка split-дерева/табов/сплиттеров, drag-to-dock/float, resize мышью, интеграция с ui_immediate/ui_render | P1 | done | `docs/tasks/UI-053b-dock-ui.md` | Принято 30.12.2026; `ui_dock.rs` + `ui_dock_ui.rs`, 15 тестов, 582 lib-теста |
| UI-054 | `ui_render`: UI batch путь в Renderer (headless+GL), scissor/blend/atlas | P0 | done | `docs/tasks/UI-054a-ui-render-headless.md`, `docs/tasks/UI-054b-ui-render-gl.md` | UI-054a software renderer + UI-054b GL submit_ui (живой GL-чек), 477 lib-тестов |
| UI-055 | `ui_hud` retained: дерево/ECS, anchors/flex/grid, стили, текст/картинки, состояния, привязки | P0 | done | `docs/tasks/UI-055-ui-hud.md` | Принято 30.12.2026; `ui_hud.rs` (anchor/flex, hit-test, JSON), 20 тестов, 518 lib-тестов; анимации/биндинги — UI-056 |
| UI-056 | HUD states/animations: состояния/переходы, tween/easing/spring/timeline, пауза/детерминизм dt, bindings (health/score/menu state) | P1 | done | `docs/tasks/UI-056-hud-anim.md` | Принято 30.12.2026; `ui_hud_anim.rs`, 23 теста, 541 lib-тест |
| UI-057 | `node_editor`: pan/zoom, ноды/связи, hit-test, drag/selection/marquee/minimap | P1 | done | `docs/tasks/UI-057-node-editor.md` | Принято 30.12.2026; `ui_node_editor.rs`, 21 тест, 562 lib-теста |
| T-053 | GA-адаптер UI: UiPoint/UiTransform/UiClip/hit-test/animations/pan-zoom на GA (2D-проективная подалгебра или PGA3D z=0; масштаб — dilation/оператор), boundary в UiDrawList остаётся пиксельным | P0 | done | `docs/tasks/T-053-ui-ga-adapter.md` | Принято 30.12.2026; `ui_ga.rs`, 15 тестов, 352 lib-теста; интеграция с ui_core — после UI-050 |
| T-030 | UI-модель и draw list (CPU): items, z-order, visibleMode, hit-test, layout | P1 | todo | `docs/tasks/T-030-ui-model.md` | Идея из легаси `nodes/uin` |
| T-030b | UI Renderer adapter (headless + GL) | P1 | todo | `docs/tasks/T-030b-ui-renderer.md` | Зависит от T-030 |
| T-031 | Render graph nodes (Material/Camera/Scene/RenderToTexture) | P1 | todo | — | Идея из `nodes/rendern`; нужен дизайн Value/графа |
| T-032 | Mesh v3: нормали, OBJ vn, lit-шейдеры и GL lit-путь с fallback | P1 | done | `docs/tasks/T-032-mesh-normals-lighting.md` | Принято 30.12.2026; native GL подтверждён 02:40 (render-check + DEMO-002b) |
| T-033 | Spatial audio: Doppler + скорость звука | P2 | done | \docs/tasks/T-042-spatial-doppler.md\ | Закрыто в T-042 (30.12.2026); авторесемплинг — отдельная задача |
| T-034 | AssetManager: search paths, unified auto-load, cache management | P2 | done | `docs/tasks/T-034-asset-pipeline.md` | Принято 29.12.2026; 18 тестов assets |
| T-034b | AssetManager: монтирование 3PAK и загрузка текстур/мешей из паков (кэш, unmount, ошибки) | P2 | done | `docs/tasks/T-034b-asset-pack-loading.md` | Принято 30.12.2026; mount/unmount/entries/load_pack_*, 31 тест assets, 619 lib-тестов |
| T-035 | Execution backends: fixed-step/frame-barrier/adaptive + sandbox/timeouts | P2 | done | `docs/tasks/T-035-execution-scheduler.md` | T-035a принят 30.12.2026 (613 lib-тестов); process-sandbox/timeouts — T-035b |
| T-035b | Process-sandbox/вытесняющие таймауты kernel'ов (отдельные процессы/кооперация; вне one-process Rust) | P2 | todo | — | После T-035a; не блокирует DAG |
| T-036 | DSL/скриптовый слой графов | P2 | todo | — | Идея ArxCore/GenThree; ADR |
| T-037 | Собственный shader DSL/компилятор в духе .asc/altona | P2 | todo | — | ADR-009 |
| T-038 | Плагины/extension API | P2 | todo | — | Идея ArxCore |
| T-039 | Сжатие/упаковка ассетов | P2 | in-progress | `docs/tasks/T-039a-compression-codec.md` | T-039a LZ-кодек принят 30.12.2026 (630 lib-тестов); интеграция в 3PAK — T-039b |
| T-058 | Именованные параметры/текстуры материала + рефлексия `shader.rs` (идея легаси `render/material.cpp`; типизированные uniforms, лимиты, сериализация) | P2 | done | `docs/tasks/T-058-material-params.md` | T-058a принят 30.12.2026 (598 lib-тестов); GL-биндинг — T-058b |
| T-058b | GL-биндинг `MaterialDesc`: custom shader, установка uniforms/textures по рефлексии, native-проверка | P2 | todo | — | Зависит от T-058a; после T-031/T-037 |

## Завершённые задачи

- **T-000** — `audio_graph.rs` (AudioGraph: prepare/reset/process_block без
  аллокаций, render_to_asset/render_to_wav), `SpatialProcessor` (адаптер
  Spatializer к AudioProcessor, моно/стерео), тесты, документация, коммит.

## Правила ведения

1. Перед выдачей задачи субагенту создать/уточнить ТЗ в `docs/tasks/`.
2. В таблицу добавлять только задачи с понятным критерием приёмки.
3. После приёмки — статус `done`, запись в `docs/shifts/`, коммит.
4. Блокеры фиксировать в `docs/TASKS.md` и журнале смены.
| T-044d | GA-анимация: ключевые кадры моторов, easing, детерминированная выборка (Motor::slerp) | P1 | done | \docs/tasks/T-044d-ga-animation.md\ | Принято 30.12.2026; 23 теста, 337 lib-тестов |

## Задачи из обратной связи владельца по DEMO-002/003 (30.12.2026 13:25)
| T-060 | Звук в DEMO-002/оконном примере: подключение аудиодвижка (события/эмбиент, real-time safe процессор) | P1 | done | `docs/tasks/T-060-demo-audio.md` | Принято 30.12.2026; пример 9 тестов, real-time safe DemoAudio, fallback без устройства |
| T-061 | Импорт OBJ: конвертация осей/единиц/нормалей/UV в мат. движок (GA), выбор объектов/групп | P1 | done | `docs/tasks/T-061-mesh-import-conventions.md` | Принято 30.12.2026; mesh_import.rs (4 системы координат, GA, winding/UV/scale), 16 тестов, 646 lib-тестов |
| T-062 | Импорт FBX (бинарный/ASCII подмножество) → MeshAsset v3/TextureAsset с конвертацией осей/единиц | P1 | in-progress | `docs/tasks/T-062a-fbx-importer.md`, `docs/ANIMATION_RESEARCH.md` | T-062a принят 30.12.2026 (cat.fbx: 7400/202MB/1 меш/1.47M вершин/нормали/UV); T-062b материалы/текстуры, T-062c..g скелет/анимации/профилирование — todo (см. ниже); cat.fbx — статический меш без Skin/Animation |
| T-063 | Система частиц: детерминированная CPU-симуляция + рендер/интеграция | P1 | done | `docs/tasks/T-063-particles.md` | CPU-симуляция принята 30.12.2026 (Arena Agent, `arena/b4801730-frangine` 6daa9f5): `particles.rs`, 22 теста, 828 lib-тестов; рендер — T-063b |
| T-063b | Рендер частиц: billboard/инстансинг/шейдер + интеграция в demo | P1 | done | `docs/tasks/T-063b-particle-render.md` | Принято 30.12.2026 (`iceman-free`): particle billboard shaders, DrawParticles, upload/update batches, blending/depth, GL+headless; 985 lib-тестов; визуал — DEMO-003 |
| T-064 | Динамический свет: несколько источников point/directional в GPU/CPU, лимиты/fallback | P1 | done | `docs/tasks/T-064-dynamic-light.md` | Принято 30.12.2026 (`iceman-free`): RenderLighting/PointLight/SetLighting, 8 point lights в lit/skinned GLSL 120, native-render-check ok; 2 чужих fbx-теста ещё падают (T-062d) |
| T-065 | Диалоговая система: JSON-схема, state machine, условия/эффекты, UI-диалог, headless-тесты | P1 | done | `docs/tasks/T-065-dialogue-system.md` | Ядро принято 30.12.2026 (free model): `dialogue.rs`, 52 теста, 806 lib-тестов; UI-диалог — T-065b/DEMO-003 |
| T-065b | UI-диалог: панель на `ui_immediate`/`ui_text`/`UiDrawList` (спикер/портрет/перенос строк/choices/клавиатура+мышь/кэш, headless-тесты) | P1 | done | `docs/tasks/T-065b-dialogue-ui.md` | Принято 30.12.2026: `ui_dialogue.rs`, 22 теста; русские подсказки — LOC-001b/демо; интеграция в DEMO-003 |
| T-066 | Изометрическая камера/мир, персонажи, коллизии/взаимодействие | P1 | in-progress | `docs/tasks/T-066a-iso-world-controller.md` | T-066a CPU-ядро принято 30.12.2026 (Arena Agent `arena/8d4e1189` + фикс 7 тестов платным): `iso_world.rs`, 62 теста; T-066b камера/рендер/демо — todo |
| T-066b | Визуал DEMO-003: изометрическая камера, персонажи/скиннинг, сцена, интеграция DialogUI/света/частиц/звука в `examples/iso_rpg` | P1 | in-progress | `docs/tasks/DEMO-003-isometric-rpg.md` | ТЗ детализировано 30.12.2026 17:05; реализация — DEMO-003 |
| T-067 | Кроссплатформенная компиляция игры/движка (ПК / Mobile / Console): портируемое ядро/игра, адаптеры Windows/Linux(WSL позже)/macOS/Android/iOS/консоли, чек-листы целей, CI-матрица; не MVP, production-grade | P1 | todo | `docs/ARCHITECTURE.md`, `docs/ENVIRONMENT.md` | Текущий приоритет — Windows UI/тулинг; WSL-тесты позже; консоли/мобильные требуют SDK/лицензий; зафиксировано 30.12.2026 |
| EDITOR-001 | Универсальный GUI-редактор 3Tone (`examples/editor`): dock-панели, 3D Viewport, Node Graph/Inspector/Console/Content Browser/Profiler, сохранение проекта JSON | P0 | done | `docs/tasks/EDITOR-001-universal-editor.md` | Принято 30.12.2026 (платный субагент, 20 мин): `cargo run --example editor`; 29 тестов примера, 860 lib-тестов; живой запуск/скриншот; T-062d fbx clippy — в гейтах |
| LOC-001a | Русификация редактора и DEMO-002, кириллический fallback-шрифт, проверка/фикс кириллицы `font.rs`/`ui_text.rs` (шейпинг/кернинг/пути/тесты) | P0 | done | `docs/tasks/LOC-001a-russian-editor-demo.md` | Принято 30.12.2026 (платный, 16 мин): редактор RU/EN (RU default), кириллические 5×7 глифы, arena_demo RU, тесты кириллицы/путей; пример editor 41 тест, arena_demo 11 |
| LOC-001b | Русификация `ui_dialogue.rs`/CLI/help/HUD/DEMO-003 + единый слой локали (RU default, EN опция) | P1 | done | `docs/LOCALIZATION.md` | Принято 30.12.2026: `locale.rs` (Locale/DialogueStrings, RU default, EN опция), русские подсказки/ошибки `ui_dialogue.rs`, русский CLI/`--help`/ошибки `main.rs`; locale 8/ui_dialogue 26/bin 9 тестов; HUD/DEMO-003 — в примере |
| DEMO-003 | Маленький изометрический RPG-проект: персонажи, диалоги, квест, звук/свет/частицы | P1 | in-progress | `docs/tasks/DEMO-003-isometric-rpg.md` | ТЗ готово 30.12.2026 17:05 (`examples/iso_rpg`: `game.rs`/`render.rs`/`audio.rs`/`text.rs`, скиннинг, свет, частицы, RU UI, headless-тесты); черновики прерванных агентов сохранены, реализация передана Gemini 17:24 |
| LOC-001c | Русификация оставшихся Display/ошибок ядра (`ui_core`/`ui_text`/`ui_render`/`font`/`image`/`assets`/`pack`/`json`/`render`/`mesh_import` и др.) + обновление тестов | P1 | done | `docs/LOCALIZATION.md` | Принято 30.12.2026: ч.1 (10 модулей), ч.2a iso_world/particles, ч.2b платформа, ч.2c dialogue, ч.2d аудио, ч.2e fbx; все тесты зелёные; examples FPS→КАДР/С |
| DEMO-003b | Главное меню «Начать/Сохранить/Загрузить» + 3D-кот в превью + JSON save/load | P1 | done | `docs/tasks/DEMO-003b-menu-save-cat-preview.md` | ТЗ 30.12.2026 18:38 по запросу владельца; выполняется paid-агентом вместе с интеграцией кота/частиц |

## Анимация и риг на PGA3D (исследование 30.12.2026)

Основание: `docs/ANIMATION_RESEARCH.md`, `docs/ADR/ADR-014-animation-rig-pga.md`.
Источники: DeepSeek web «PGA3D анимация», ChatGPT web «Исследование рига и
анимации», Arena Agent PR (`arena/8fc8073b-frangine`, `d5fc22e`), собственный
разбор `cat.fbx` (7400, 202 МБ: статический меш без Deformer/Skin/Cluster/
LimbNode/AnimationStack; `Lcl Scaling=100` × `UnitScaleFactor=1.0/100`; 4
embedded PNG; 382 588 CP / 1 470 774 polygon vertex).

| ID | Задача | Приоритет | Статус | ТЗ | Примечание |
| --- | --- | --- | --- | --- | --- |
| T-062b | FBX материалы/встроенные текстуры `cat.fbx` (`Material`/`Texture`/`Video`/`Content` → `TextureAsset`/`MaterialDesc`, PBR-слоты, лимиты/без копий R-блобов) | P1 | done | `docs/tasks/T-062b-fbx-materials-textures.md` | Принято 30.12.2026 (free model); `FbxMaterial`/`FbxBlobRef`/`blob_bytes`, 9 тестов, реальный cat.fbx 1 материал + 4 текстуры/PNG, 754 lib-тестов |
| T-062c | FBX Model hierarchy + `GlobalSettings` (units/axes/time) + Model transforms/RotationOrder/PrePost/Pivots/Inherit; двухстадийный импорт | P1 | done | `docs/tasks/T-062c-fbx-hierarchy-settings.md` | Принято 30.12.2026 (free model): GlobalSettings/hierarchy/RotationOrder/euler->Motor/local_rigid_motor, 29 тестов, 857 lib-тестов; cat.fbx проверен |
| T-062d | FBX Deformer/Skin/Cluster: `Indexes/Weights/Transform/TransformLink/LinkMode`, CP→vertex mapping (UV-швы), top-4+перенорм, `ImportReport`, `SkeletonAsset`-данные | P1 | done | `docs/tasks/T-062d-fbx-skin-cluster.md` | Принято 30.12.2026 (платный, 10 мин): `parse_fbx_skinning`, `FbxSkin`/`FbxCluster`/`FbxSkinningType`/`FbxLinkMode`, `control_point_indices`; 83 fbx-теста, 913 lib; cat.fbx: 0 скинов, CP remap проверен; интеграция в SkinWeights/Skeleton — дальше |
| T-062e | FBX AnimationStack/Layer/CurveNode/Curve: KTime i64, `KeyValueFloat`/`KeyAttrFlags`/`Default`, Euler per RotationOrder + unwrap, sparse union | P1 | done | `docs/tasks/T-062e-fbx-animation.md` | Принято 30.12.2026 (Arena Agent PR #16, `b7ff18c`): `parse_fbx_animation`/`FbxAnimation*`, лимиты/тесты; интегрируется в main (merge с локальными T-062h/T-062g — отдельно) |
| T-062f | FBX BlendShape/Morph (`BlendShape`/`BlendShapeChannel`/`Geometry Shape`) | P2 | todo | `docs/ANIMATION_RESEARCH.md` §7.1 | После T-062d/T-077 |
| T-062g | FBX importer memory/perf profiling на `cat.fbx` (202 МБ, 1.47M polygon vertex) | P1 | todo | `docs/ANIMATION_RESEARCH.md` §7.1 | Замеры/без избыточных копий |
| T-062h | Риг кота в Blender → экспорт skinned FBX → импорт рига в движок и кот в DEMO-003 (проверка экспорта/импорта на реальном персонаже) | P1 | done | `docs/tasks/T-062h-fbx-rig-export-cat.md` | Этап A готов 17:12: `tools/blender/rig_cat.py`, 22 кости/веса ≤4/Idle+Walk, `cat_rigged.fbx` 27.26 MiB + albedo 1024 (untracked), рендеры/реимпорт ok; выявлены 3 блокера парсера; этап B (fbx_rig + фиксы + демо) с 17:18 |
| T-070 | ADR-014 + математический контракт; `ga.rs`: `Motor::normalize_unit`/blend (DQS: sign alignment + Study condition) + `nlerp`, решение по `sclerp`/`slerp` | P1 | done | `docs/tasks/T-070-motor-blend-dqs.md` | Принято 30.12.2026; `project_unit`/`normalize_unit`/`blend`/`nlerp`, 10 тестов, 685 lib-тестов |
| T-071 | `skeleton.rs`: `SkeletonAsset` (topological joints, rest/bind/inv_bind `Motor`, flags/limits, version) + `Pose` (preallocated, FK без аллокаций) + валидация/JSON | P1 | done | `docs/tasks/T-071-skeleton-pose.md` | Принято 30.12.2026; 12 тестов, 697 lib-тестов; JSON — T-071b |
| T-072 | `skinning.rs`: CPU-эталон PGA-LBS + PGA-DQS (top-4, нормали/касательные, zero-weight fallback, `SkinningMode`) | P1 | done | `docs/tasks/T-072-skinning-cpu.md` | Принято 30.12.2026; 20 тестов, 717 lib-тестов; candy-wrapper oracle |
| T-073 | `animation.rs` (расширение `ga_animation.rs`): `AnimationClip`/треки/keys/sampler (step/linear/slerp/nlerp), loop modes, `AnimationPlayer` (тики/сек, pause/speed), cursor cache | P1 | done | `docs/tasks/T-073-animation-clip-player.md` | Принято 30.12.2026; 16 новых тестов, 733 lib-тестов; cursor cache/zero-alloc |
| T-074 | GPU LBS palette (GLSL 120/330): `a_joints`/`a_weights`, `u_bone[N]`, capacity discovery, model-space skinning, `Renderer`/`DrawCommand`, CPU fallback | P1 | done | `docs/tasks/T-074-gpu-lbs-palette.md` | Принято 30.12.2026; shader/render/platform_gl/headless + проброс native/win32/x11; живая GL-проверка ok; 745 lib-тестов |
| T-075 | `AnimationController`/state machine: transitions/crossfade/blend 1D/слои/маски/additive, events ring buffer, root motion, sockets | P1 | done | `docs/tasks/T-075-animation-controller.md` | Принято 30.12.2026: Arena `arena/268ff865-frangine` 8ea292d (26 тестов, MSRV 1.70 check ok — фикс `const fn set_paused`), влито в main (`ccebf17`); интеграция в DEMO-003a — далее |
| T-076 | GPU Motor/DQ palette (PGA-DQS): упаковка `Motor`→real/dual vec4, GLSL 120/330 UBO/arrays, sign alignment/Study projection, CPU/GPU parity | P1 | todo | `docs/ANIMATION_RESEARCH.md` §3.3, §7.2 | Предпочтительный путь персонажей |
| T-077 | Morph targets (CPU+GPU): `MorphAsset` sparse/dense, веса в `Pose`, morph до skinning | P2 | todo | `docs/ANIMATION_RESEARCH.md` §1.4, §7.2 | Не блокирует DEMO-003 |
| T-078 | IK/процедурно на PGA3D: two-bone analytic + pole/soft IK, joint limits (swing-twist), look-at/aim clamp, spring, override/blend с keyframe | P1 | todo | `docs/ANIMATION_RESEARCH.md` §5, §7.2 | Для DEMO-003: ноги/голова |
| T-079 | FABRIK/CCD с лимитами и фиксированным бюджетом итераций | P2 | todo | `docs/ANIMATION_RESEARCH.md` §5.2-5.3, §7.2 | Хвосты/цепи/пальцы |
| T-080 | Retargeting (socket/имя-маппинг) + сжатие клипов (offline квантование/keyframe reduction) | P2 | todo | `docs/ANIMATION_RESEARCH.md` §4.7-4.8, §7.2 | Production |
| T-081 | Animation production hardening: profiler-гейты 0 аллокаций, memory budgets, stress 100+ NPC, LOD/crowd, resource lifecycle | P2 | todo | `docs/ANIMATION_RESEARCH.md` §7.2 | После базового рига |
| T-082 | `ga_animation.rs` эволюция: явные `Motor::nlerp`/`sclerp`/`Rotor` slerp, семантика `Motor::slerp` (OQ-02), совместимость `MotorTrack` | P1 | todo | `docs/ANIMATION_RESEARCH.md` §4.2, §8 | После T-070 |
| T-083 | PGA3D meet/join и примитивы: line/plane from points, пересечения/расстояния/знак, frustum из камеры, ray/plane/segment, golden vs аналитический/матричный оракул | P1 | in-progress | `docs/GA_DIRECTIONS.md` §3.1 | Фундамент для culling/коллизий/триггеров |
| T-084 | Обобщённое предвычисленное GA-ядро: `AlgebraSpec` + предвычисленные таблицы (product/wedge/contraction/reverse/blade projections) для PGA3D (3,0,1), CGA3D (4,1,0), Minkowski/STA (3,1,0), GA11/GA10; существующие типы — совместимые специализации; zero-deps/MSRV | P1 | todo | `docs/GA_DIRECTIONS.md` §3.2, `docs/ADR/ADR-015-precomputed-ga-core.md` | Ключевое требование владельца: GA не жёстко PGA |
| T-085 | Блейд-проекции и оптимизация: специализированные формулы Motor/PGA3D (compose/inverse/apply_point/plane), разреженные операции CGA3D; parity/бенчмарки против плотного обхода; SIMD — позже после профилирования | P1 | todo | `docs/GA_DIRECTIONS.md` §3.3 | До любых обещаний производительности |
| T-086 | GPU Motor-путь (прототип): упаковка Motor 8×f32 в uniforms/UBO, GLSL 120/330 сэндвич позиции/нормали, палитра суставов в моторах; parity с CPU/матричным путём 1e-4, бенчмарк, матричный fallback | P1 | todo | `docs/GA_DIRECTIONS.md` §3.4, `T-076` | Не удалять матрицы до доказанного выигрыша |
| T-087 | CGA3D геометрия/зоны: конформные точка/плоскость/сфера/окружность/линия, translator/rotator/dilator/motor, расстояния/пересечения/касания/знак; зоны слышимости/триггеры/коллайдеры; тесты/бенчмарки CPU | P1 | in-progress | `docs/tasks/T-087-cga3d-geometry.md` | ТЗ 30.12.2026 18:08 (сфера — первоклассный примитив); часть 1 в работе у iceman-free; интеграция в hot path — после порогов |
| T-088 | CGA3D ткани/мягкие тела/порезы (R&D-спайк): конформные деформеры, детерминированная фиксированная симуляция, локальные порезы/разрывы с сохранением топологии/границ/ориентации; тесты/бенчмарки/отчёт; без интеграции в ядро до ADR | P2 | todo | `docs/GA_DIRECTIONS.md` §3.6 | Запрос владельца; R&D, не обещание |
| T-089 | Minkowski/STA (3+1) физика/оптика/волны через T-084 + обзор GA-ML/GCAN/vision/robotics (спиноры, геометрический якобиан); исследовательские спайки/ADR, без сторонних ML-зависимостей в ядре | P3 | todo | `docs/GA_DIRECTIONS.md` §3.7 | Исследовательское направление |
| T-090 | Единая сцена PGA+CGA: канонический `Motor` (PGA) как источник истины поз + CGA3D-адаптер (`embed_motor`/`motor_from_cga_versor`, точки/плоскости/сферы), `SceneQuery`/`CgaFrustum` смешанные запросы, сфера как примитив сцены; Minkowski/STA — отдельный слой | P1 | todo | `docs/tasks/T-090-ga-scene.md`, `docs/GA_DIRECTIONS.md` §3.8 | Зависит от T-087/T-084 и мержа T-091 ч.1 (`cga.rs`); не тащить Cl(4,2) в основную сцену |
| T-091 | CGA/PGA аналитические запросы для рендера/света: ray/segment/plane/sphere/окружность, аналитические пересечения и нормали, тени/зоны света/облака точек; интеграция в `ga_lighting`/`SceneQuery`/culling; тесты/бенчмарки | P1 | todo | `docs/GA_DIRECTIONS.md` §3.9 | Использовать CGA3D-сферу T-087; GPU — после parity/бенчмарков |
| T-092 | Световые поля/пробы на моторах: irradiance/light-probe/ambient как GA-поля/семплы с Motor/rotor-преобразованием; сравнение с SH/октаэдральными пробами/precomputed-матрицами; формат/тесты/бенчмарки | P1 | todo | `docs/GA_DIRECTIONS.md` §3.9 | Без необоснованных заявлений про «вращение SH через CGA» |
| T-093 | Гибридный рендер-прототип: растровый PGA-проход (T-086) + отдельный CGA-проход аналитических лучей (отражения/тени/сферы/облака точек) как `RenderPass`/узел; скриншоты/бенчмарки, без замены основного пайплайна | P2 | todo | `docs/GA_DIRECTIONS.md` §3.9, T-090/T-091 | После T-086/T-090/T-091 |
| T-094 | Neural-GASh / GA-ML radiance transfer: исследование CGA-признаков и предсказания PRT/освещения; только offline-обучённые компактные веса/шейдер-инференс или отдельный тулинг, без ML-зависимостей в ядре | P3 | todo | `docs/GA_DIRECTIONS.md` §3.9 | Research/ADR; проверить внешние заявления собственными замерами |
| T-095 | STA-волновая оптика (Cl(3,1)): дифракция/интерференция/волновые эффекты через T-084/T-089; только офлайн/спецэффекты/исследование, не основной real-time пайплайн | P3 | todo | `docs/GA_DIRECTIONS.md` §3.9 | Research/ADR |
| T-096 | Единое GA-ядро (kernel unification): один канонический источник сигнатур/таблиц/операций (`ga_precomputed` ↔ `ga.rs`), специализированные горячие типы как обёртки/специализации; parity/fuzz-тесты, без ломки API `Pga3d`/`Motor`/`Cga3d` | P0 | in-progress | `docs/ADR/ADR-016-ga-object-operator-architecture.md`, `docs/GA_DIRECTIONS.md` §3.2 | Ч.1 (parity/fuzz 300×4 + canonical direction) принята 30.12.2026 (`12ea19e`, `ga_precomputed::` 36, `ga::` 77); осталось делегирование общих операций `ga.rs`/удаление дублей таблиц |
| T-097 | Типизированная геометрическая объектная модель: сигнатура/алгебра, грады, семантика (Point/Line/Plane/Sphere/Motor/Field), система координат/единицы, `GaBinaryOperator` `F(A,B)->C`, явные конверсии вместо `with_role`-магии; обратная совместимость | P0/P1 | in-progress | `docs/ADR/ADR-016-ga-object-operator-architecture.md`, `docs/GA_ARCHITECTURE_REVIEW.md` | Ч.1 принята 30.12.2026 (`b987bd4`: `ga_field.rs` — AlgebraKind/GeometryKind/GradeMask/UnitDimension/GaValueDescriptor, typed schema 2 JSON, `GaBinaryOperator` + `MotorSandwichBinaryOperator`, legacy schema 1; `ga_field::` 33); ч.2 — ObjectContext (frame/units/time) + typed wrappers/конверсии, затем T-097-B поля |
| T-098 | GA-операторы графа: `GeometricProduct`/`Wedge`/`LeftContraction`/`Sandwich`/`Meet`/`Join`/`GaBinaryOp`/`GaFieldOperator` + типизированные порты/ошибки/JSON/тесты executor | P1 | todo | `docs/tasks/T-098-ga-operators.md`, `docs/GA_ARCHITECTURE_REVIEW.md` §4 | GA как вычислительный язык графа; ч.1 PGA+typed `GaValue`, ч.2 CGA/домен после T-090/T-091 |
| T-099 | Доменные операторы с физической семантикой: акустика `F(source, space, material)->paths/response` → `AudioGraph`; свет `F(light, surface, material)->shading/field`; явные единицы/лимиты/детерминизм | P1 | todo | `docs/GA_ARCHITECTURE_REVIEW.md` §4 | Поверх T-091/T-092 и `ga_acoustics`/`ga_lighting` |
| T-100 | GA UI Core: постепенный перевод `ui_core`/hit-test/transform/clip/node-editor/dock на 2D-GA (`ui_ga`) с сохранением контрактов/производительности; тесты/бенчмарки | P1 | todo | `docs/GA_ARCHITECTURE_REVIEW.md` §4 | Устранить разрыв `ui_ga` vs `ui_core` |
| DEMO-003a | Изометрическая RPG-анимация: герой/NPC (один скелет), idle/walk/attack, look-at в диалогах, footstep/hit события, root motion in-place | P1 | todo | `docs/DEMOS.md`, `docs/ANIMATION_RESEARCH.md` §7.3 | Минимум: T-070..T-076 + T-078 |
