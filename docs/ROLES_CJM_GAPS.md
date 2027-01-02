# 3Tone — роли индустрии, CJM мейнстрим-движков и новая карта прорех

Дата: 02.01.2027. Автор: Owner Agent. Метод: аудит фактических систем
3Tone (`3tone/rust/src/*.rs` — 106 модулей, `examples/editor/*`,
`docs/TASKS.md`) + типовые CJM/роли геймдев- и мультимедиа-команд
(Unreal/Unity/Godot + Blender/Maya/Substance/Houdini + FMOD/Wwise/Ableton +
Premiere/After Effects/Nuke/Unreal Sequencer/Imagine/XR-пайплайны).
Цель — не копировать мейнстрим, а увидеть **что именно не покрыто
нашими системами** и какие пробелы закрывать в первую очередь.

**Стратегическая поправка владельца (02.01.2027):** встроенный
**GA-«Blender» внутри движка** (процедурный DCC: моделинг, UV, скульпт/
деформеры, ретопология, PBR-текстуры/запекание, риггинг, анимация) —
**утверждённая фича**, а не опциональная интеграция. Причина: у 3Tone другой
математический аппарат (PGA/CGA/GA), поэтому обмен с внешними DCC
(Blender/Maya/3ds Max/Substance) даже через «лучшие» экспортёры даёт
артефакты на границе ассет → движок. Поэтому экосистему (DCC, текстуры,
материалы, анимация, аудио, рендер-пайплайн) пишем преимущественно свою;
внешние форматы/инструменты — только мост для импорта легаси-ассетов и
совместимости, а не основа пайплайна.

**Принцип zero-soft-vendor для CJM (подтверждён владельцем 02.01.2027):**
zero-deps/zero-soft-vendor распространяется на всю CJM-команду. Из-за
собственного математического аппарата (PGA/CGA/GA) нельзя опираться на
Blender/Maya/Houdini, внешние аудиодвижки/DAW, анимационные пакеты,
композиторы/NLE и т.п.: конвертеры на границе «внешний инструмент → 3Tone»
всегда будут давать артефакты у пользователей. Поэтому **все системы CJM
должны быть проприетарными и встроенными в пакет 3Tone/Редактора**:
DCC (моделинг/скульпт/UV/текстуры/запекание/риг/анимация), аудио-станция
(синтез/семплер/секвенсор/микшер/DSP/декодеры/стриминг), анимация
(таймлайн/кривые/стейт-машины/motion matching/липсинк), материалы/шейдеры,
VFX/частицы, свет/GI/запекание, катсцены/секвенсор, композитинг/видео/NLE,
цветоуправление, сборка/публикация. Внешние форматы/CLI-конвертеры — только
вторичный мост для импорта легаси; **внешний инструмент не считается
покрытием CJM-стадии/роли** в скоркарте. Наличие такой зависимости в
сценарии роли фиксируется как прореха (❌/🟡) и задача на собственный
встроенный аналог в 3Tone/Редакторе.

Легенда: ✅ есть система/слой и проверен тестами; 🟡 ядро есть, но нет
UI/рабочего места/интеграции или это R&D; ❌ системы нет; 🧪 R&D-прототип.

**Критерий оценки владельца (02.01.2027 11:00):** процесс и продукт далее
оцениваются по **наполненности CJM для полных геймдев- и мультимедиа-команд**
(этот документ — скоркарта). Каждая задача/волна должна явно двигать одну
или несколько стадий CJM/ролей; приёмка волны обновляет статусы ниже и
матрицу раздела 3, а бэклог раздел 5 синхронизируется с прорехами.

### CJM-скоркарта (статус-срез 02.01.2027 11:00 GMT+3)

| Стадия CJM | Статус | Что уже есть в 3Tone | Главные прорехи |
| --- | --- | --- | --- |
| 1. Onboarding/проект | 🟡 | Project Manager, `project.ogon`, recent projects, шаблонные демо, CLI help | нет шаблонов/мастеров проекта, онбординга/туториалов, ролей/прав проекта |
| 2. Импорт/ассеты | 🟡 | asset pipeline core + Asset Browser UI (manifest/hash/reimport/import), OGON-only, glTF 2.0 (geometries/materials/textures/PBR/morph/skins/animations/scenes/cameras), FBX/OBJ/PNG/BMP/TGA, WAV, HDR (T-326i в работе) | нет EXR/JPG/JPEG/WebP, OGG/MP3/Opus, glTF vertex colors/tangents, EXR/видео; импорт FBX-анимаций/скинов в UI ограничен; нет авто-импорта/превью материалов/зависимостей в UI |
| 3. Авторинг/блокинг | 🟡 | World/Location, DCC mesh (примитивы/extrude/inset/bevel/loop-cut/UV/bake/rig/IK/OGON), Animation workspace (клипы/треки/ключи/события/клик-drag/play/OGON), Materials library UI + PBR (metallic-roughness/emissive/occlusion maps), Story workspace + Play preview (`StoryRuntime`), LAN-co-op, Physics (rigid/AngularLimit/Motor/Spring/ragdoll OGON), AI (NavGrid/FlowField/BT/Utility/Perception), Audio core/MIDI parse/synth/writer/DSP effects (в работе), Particles CPU | нет скульпта/ретого/текстур-пейнта/материал-граф UI, VFX-редактора, Audio workspace/DAW-секвенсора, Lighting/Terrain/Atmosphere UI, Sequencer/катсцен, world streaming/массовых локаций, navmesh/NPC-редактора, 3D-preview анимации |
| 4. Интеграция | 🟡 | scenario runtime (цели/переменные/диалоги/OGON save), GA graph/execution/DSL, script/plugin runtime (sandbox DSL, OGON manifest/bundle, CLI), game 2D Scene/GameLoop, net/game replication, audio graph/presets, external `convert-*` | нет полноценного ECS/gameplay-фреймворка (инвентарь/способности/триггеры/квесты как runtime), сохранений состояния игры, Play-режима редактора, интеграции сценария с объектами/триггерами мира |
| 5. Итерация/предпросмотр | 🟡 | редактор viewport/picking/gizmo/undo, DCC wireframe/rig/UV/bake preview, Animation preview (AnimationPlayer) + Story Play, GL-рендер/PBR/skinned PBR, `pbr-render-check`, CUDA/GA backend, headless smoke/profile | нет Play/Test-режима (запуск локации/сценария/игры из редактора), hot-reload, 3D-предпросмотра анимации/физики по кнопке Play |
| 6. Ревью/плейтест | 🟡 | LAN co-op session (живой тест 2 машин: launch/join/edit/remote changes OK), session token/invite/rate-limit/audit, review comments + audit UI (OGON `saves/review.ogon`), ReplayRecord/Inspect/Verify/Diff (CLI) | нет синхронизации комментариев/ревизий по сети, облака/relay, прав/утверждений, задач/треккера, телеметрии/плейтест-метрик, UI replay |
| 7. Оптимизация/полировка | 🟡 | лимиты/аудит (`LIMITS_AUDIT`), profiling (`profile.rs`), GA lowering optimizer (T-314 18415→5008), AVX2/SSE/NEON SIMD 4/8-lane, CUDA parity/бенчи, PBR GL check, 2900+ тестов, CI | нет GPU/RAM-профайлера в UI, бюджетов кадра/платформ, shadow/occlusion/streaming/LOD-политики, PBR normal maps/TBN |
| 8. Сборка/упаковка | 🟡 | `pack` 3PAK v1/v2, `cook` проекта (manifest, детерминизм, атомарность, `saves/` исключён), `--compress auto|none|force`, `verify-pack`, CI (fmt/clippy/tests/MSRV), release docs | нет installer/архива runtime, платформенных конфигов сборки, символов/краш-репортов, подписи/обновлений, cook-пайплайна из редактора, шаблонов CI проекта |
| 9. Релиз/поддержка | 🟡 | OGON-версионирование, CHANGELOG/README/RUST_MIGRATION, MSRV, backward-compat тесты, automation смен | нет миграционного тулинга форматов/версий ассетов, аналитики/телеметрии, автообновления, полного пайплайна локализации (RTL/сложные скрипты/импорт-экспорт строк), store/платформенных релизов |

**Покрытие ролей (сводно; детали — раздел 3):**
- **✅/🟡 сильные:** Engine/Core, Graphics (GL+PBR+skinned+textures+GPU backend),
  Rigger (DCC rig/IK/weights), Tools/Pipeline/CLI, Network LAN-co-op,
  Gameplay-base (Story runtime/GA/DSL/script runtime), QA-base (tests/smokes/
  replay), Build-base (cook/pack/verify).
- **🟡 средние:** Game/Level Designer, Narrative/Quest, Technical Artist,
  Animator, Audio Designer/Implementer, AI Programmer (NavGrid/FlowField/BT/
  Utility/Perception), Localization (RU/EN/plural/pseudo/catalog + UI),
  Co-op Review.
- **❌/🟡 слабые (приоритет следующих волн):** Play/Test + ECS/gameplay+
  сохранения игры; VFX-редактор/GPU-частицы; Video/NLE/EXR/JPEG/видео;
  Lighting/Cinematic (тени/GI/Sequencer/тонмаппинг/HDR-пайплайн целиком);
  Audio workspace/DAW/сжатые форматы; Live/XR/Mobile/Console; полировка
  рендера (LOD/occlusion/GPU profiler); онбординг/шаблоны/справочник.

**Планка качества (требование владельца 02.01.2027 11:45–11:50):** каждая
система должна быть production-уровня Unity/UE/Godot и работать на реальном
железе реальных вендоров. **CPU-путь не является приоритетом и не был
запрошен владельцем:** для рендера/видео/VFX/аудио/GPU-систем первичен
реальный аппаратный путь (OpenGL/GPU-шейдеры, framebuffer/post-process,
instancing/compute, CUDA/NVPTX, HSA/AMDGPU, WASAPI, SIMD), а CPU-реализация
допустима лишь как reference/fallback для детерминированных тестов и
headless-проверок — она **не считается прогрессом CJM-системы и не может
быть основой приёмки**. Оценка зрелости:
- **L0** — контракт/формат/OGON/лимиты (не система);
- **L1** — аппаратный прототип на реальном API/железе (GL-шейдер компилируется
  и даёт эталонный пиксель, CUDA-паритет, WASAPI-поток, SIMD-путь и т.п.);
- **L2** — production-пасс на реальном железе: PBR/нормали/тени/IBL/
  post-process/HDR, GPU-частицы/instancing, realtime-аудио, сжатые/потоковые
  форматы, профилирование и бюджеты кадра; только L2 закрывает CJM-стадию/роль;
- **L3** — паритет с мейнстримом по возможностям/качеству/производительности.

Задачи в бэклоге должны указывать конкретный аппаратный путь и проверку на
реальном железе. Нельзя закрывать систему CPU-«игрушкой»; «работает на
реальной машине» = реальный GPU/API: компиляция и запуск GL-шейдеров,
GL-framebuffer/readback, CUDA/NVPTX-паритет, AVX2, WASAPI и т.д.

**Правило ведения:** после каждой принятой волны обновлять эту скоркарту
и строки раздела 3; в `docs/TASKS.md` у новых задач указывать
CJM-стадию/роль; в приёмке задачи проверять не только тесты, но и проход
CJM-сценария (UI/CLI/живой запуск/скриншот где применимо). **Zero-soft-vendor
в приёмке:** если для сценария роли требуется внешний Blender/Maya/Houdini/
DAW/аудиодвижок/анимационный пакет/NLE/композитор — задача/роль не закрыта,
даже если есть конвертер/импорт-экспорт. Внешние DCC/движки/форматы — только
мост для легаси; целевые системы — собственные модули 3Tone/Редактора в
OGON/нативном формате.

## 1. Типичные роли геймдев/мультимедиа команды

### 1.1 Руководство / продукт / продюсирование
| Роль | Типичные задачи | Инструменты мейнстрима |
| --- | --- | --- |
| Product Owner / Game Director | видение, приоритеты, roadmap, приёмка, бюджет, риски | Jira/Confluence, Notion, Steam/console backend |
| Producer / Project Manager | планирование смен/спринтов, зависимости, ревью, релиз-календарь | Jira, Trello, Perforce/Plastic SCM, Git LFS |
| Creative Director / Art Director | арт-библия, стиль, референсы, визуальное ревью | PureRef, Figma, ArtStation, Unreal Editor review |
| Release / Build Manager | версии, конфиги сборок, CI/CD, патчи, сертификация | Jenkins/GitHub Actions, Unreal BuildGraph/UAT, SteamPipe |
| Community / Marketing / Publishing | трейлеры, скриншоты, пресс-киты, страницы, UGC | OBS, Premiere, Steam/Epic pages, Discord |

### 1.2 Дизайн / нарратив
| Роль | Типичные задачи | Инструменты мейнстрима |
| --- | --- | --- |
| Game Designer (systems/economy/balance) | правила, экономика, прогрессия, баланс, телеметрия | таблицы/Google Sheets, Unreal Data Assets, Unity ScriptableObjects |
| Level Designer | блокинг, расстановка, свет, навигация, триггеры, плейтест | Unreal Level Editor, Unity ProBuilder, Godot TileMap/GridMap |
| Narrative Designer / Writer | главы/сцены/диалоги, ветвления, переменные, условия/эффекты | Ink/Yarn/articity, Obsidian/Word, Unreal DataTable |
| Quest / Content Designer | цели, квесты, награды, привязка к мира/триггерам, локализация | Unreal Quest/DataTable, custom tools, Twine |
| UX / UI Designer | wireframes, стиль, навигация, доступность, локализация UI | Figma, Unity UI Toolkit, Unreal UMG, Godot Theme |
| Playtest / Balance Analyst | сценарии тестов, телеметрия, воронки, метрики сложности | PlaytestHQ, Unity Analytics, Unreal Insights |

### 1.3 Арт / технический арт / анимация
| Роль | Типичные задачи | Инструменты мейнстрима |
| --- | --- | --- |
| 3D Environment / Prop Artist | моделинг, UV, PBR-текстуры, декорации, LOD, коллизии | Blender/Maya/3ds Max, Substance Painter/Designer, Marmoset |
| Character Artist | скульпт, топология, UV, текстуры, морфы, LOD | ZBrush/Blender, Substance, Marvelous Designer |
| Technical Artist | шейдеры/материалы, VFX, пайплайн, оптимизация, инструменты | Unreal Material Editor, Houdini, Substance, Python/Blueprint |
| Rigger | скелет, веса, лимиты, IK, ретаргет, тест деформаций | Maya/Blender Rigify, Unreal Control Rig |
| Animator | keyframe, таймлайн/допе-шит/кривые, клипы, события, стейт-машины | Maya/Blender, Unreal Sequencer, Unity Timeline |
| VFX Artist | частицы, Niagara/VFX Graph, спрайты/трейлы, шейдерный VFX | Unreal Niagara, Unity VFX Graph, Houdini |
| Lighting / Cinematic Artist | свет, тени, GI, камеры, sequencer, цветокоррекция | Unreal Lumen/Sequencer, Unity HDRP, DaVinci |
| Material / Shader Artist | граф материалов, текстуры, параметры, PBR-превью | Unreal Material Editor, Unity Shader Graph, Substance |
| UI Artist | 9-slice, атласы, шрифты, темы, анимация UI | Figma, Unity UI, Unreal UMG |
| Motion Designer / Generalist | 2D/3D motion graphics, рендеры, композит | After Effects, Blender, C4D, Nuke, Houdini |

### 1.4 Аудио / мультимедиа / XR
| Роль | Типичные задачи | Инструменты мейнстрима |
| --- | --- | --- |
| Composer / Music Designer | музыка, лупы, адаптивные слои, события | DAW (Ableton/Reaper/Cubase), FMOD/Wwise |
| Sound Designer / SFX | синтез/запись, вариации, пространственный звук, Doppler | Reaper, Audacity, iZotope, FMOD/Wwise |
| Audio Implementer / Mixer | аудиографы, шины, микшер, приоритеты, snapshots, локализация | FMOD Studio, Wwise, Unreal MetaSounds |
| Voice Director / Localization Audio | запись, монтаж, синхронизация с репликами, языки | Reaper, Wwise/FMOD, таблицы локализации |
| Video Editor / Compositor | NLE-таймлайн, переходы, цвет, композит, экспорт | Premiere/Resolve, After Effects, Nuke |
| Live Visual / VJ / Media Server | real-time визуал, сцены, шоу-контроль, миди/OSC | TouchDesigner, Resolume, Notch, Unreal nDisplay |
| XR / Interactive Media Developer | VR/AR, контроллеры, 6DoF, производительность | Unreal/Unity XR, OpenXR |
| Simulation / Digital Twin Engineer | импорт CAD/данных, сценарии, визуализация, метрики | Unreal Twinmotion/Datasmith, Unity, Omniverse |

### 1.5 Инженерия / QA / пайплайн
| Роль | Типичные задачи | Инструменты мейнстрима |
| --- | --- | --- |
| Gameplay Programmer | геймплей, способности, инвентарь, квесты, сохранения | Unreal C++/Blueprint, Unity C#, Godot GDScript |
| Engine / Core Programmer | ECS/сцены, память, ресурсы, сериализация, платформы | Unreal Engine, Unity DOTS, Godot core |
| Graphics Programmer | рендер-пайплайн, шейдеры, тени/GI, постобработка, GPU | Unreal RDG, Unity SRP, Vulkan/Metal/DX |
| Tools / Pipeline TD | импортёры/экспортёры, автоматизация, плагины DCC, линтеры | Python, Unreal Editor Utility, Blender scripts |
| Network Programmer | сессии, репликация, античит, LAN/онлайн | Unreal Replication, Netcode, EOS/Steam |
| Audio Programmer | DSP, стриминг, микшер, синтез, события | FMOD/Wwise SDK, Unreal Audio |
| AI Programmer | навмеш, поведение, perception, crowd, pathfinding | Unreal Behavior Tree/NavMesh, Unity NavMesh |
| QA / SDET / Automation | тест-планы, автотесты, регрессии, screenshot/perf-гейты | Unreal Gauntlet, Unity Test Framework, CI |
| Build / Release Engineer | сборка, упаковка, патчи, CI/CD, символы, краш-репорты | Jenkins, UAT, Steam/console tools |
| Localization Manager | сбор строк, перевод, RTL/сложные скрипты, QA | Lokalise/Crowdin, Unreal Localization Dashboard |

## 2. Стандартный CJM мейнстрим-движка/проекта (сквозной)

Типовые стадии, которые проходят все роли (различается глубина участия):

1. **Onboarding / выбор проекта**: шаблон/пример, структура папок, настройки
   проекта, роли/права, VCS.
2. **Импорт/ассеты**: drag&drop FBX/glTF/OBJ/PNG/HDR/аудио, пресеты импорта,
   авто-переимпорт, зависимости/ссылки, атласы/LOD/сжатие.
3. **Авторинг/блокинг**: сцена/локация, объекты, материалы, свет, камера,
   таймлайны, графы, скрипты, сценарий, аудио.
4. **Интеграция**: привязка к геймплею/сценарию/UI/аудио/сетевому коду,
   настройка данных/таблиц/состояний.
5. **Итерация/предпросмотр**: Play/Simulate, live-preview, hot-reload,
   быстрый запуск сцены/сценария/аудио, отладочная визуализация.
6. **Ревью/плейтест**: комментарии/задачи, скриншоты/видео, телеметрия,
   баг-репорты, сравнение версий.
7. **Оптимизация/полировка**: профайлер, бюджеты, LOD/шейдеры/тени,
   память, качество/локальные лимиты, доступность.
8. **Сборка/упаковка**: конфиги платформ, cook/bake, инсталлятор/архив,
   версия/чейнджлог, проверка на целевой платформе.
9. **Релиз/поддержка**: патчи, миграция форматов, локализация, аналитика,
   обратная связь, совместимость.

## 3. Соответствие ролей: что есть в 3Tone / прорехи

Обозначения: ✅ есть; 🟡 ядро/часть без UI-слоя или ограничено; ❌ нет.

| Роль | Что уже есть в 3Tone | Прорехи (по CJM) |
| --- | --- | --- |
| Product/Producer/Art Director | CLI, проект-папка `project.ogon`, Story/World/…, LAN-сессия, журнал смен; нет task/roadmap UI | ❌ нет ролей/прав проекта кроме live Host/Editor/Viewer; ❌ нет комментариев/ревью/утверждений; ❌ нет трекера задач/истории изменений проекта; 🟡 LAN-сессия есть, но нет облака/удалённых команд |
| Game Designer | `nodes.rs` + `execution.rs` (песочница/бюджеты), `scenario.rs` (главы/сцены/цели/переменные/диалоги), `dialogue.rs`, `dsl.rs`; Story workspace (T-294c, минимальный) | ❌ нет полноценного редактора данных/таблиц/экономики/баланса; ❌ нет визуального графа поведения/квестов в редакторе (Story панель базовая, T-294c follow-up); ❌ нет Play-режима с проверкой правил/баланса; 🟡 сценарий не привязан к объектам/триггерам локации |
| Level Designer | `examples/editor` World/Location (Outliner, gizmo, слои, инспектор, снап, пресеты/seed, генерация, автосейв), `native_scene.rs` (terrain/sky/lighting/particles/objects), `environment_kit.rs`, LAN-кооп | ❌ создание/удаление/дублирование объектов в UI, размещение ассетов/импорт из UI; ❌ редактор материалов/света/частиц/террейна в UI; ❌ Play-режим; ❌ world streaming/массовая локация; 🟡 коллизии/якоря в инспекторе, но нет navmesh/триггеров в UI |
| Narrative/Quest Designer | `scenario.rs` + OGON, `dialogue.rs` (валидация/состояния/условия/эффекты), Story workspace (базовый), `locale.rs` RU/EN | ❌ полный Story IDE (переменные/условия/эффекты/квесты/локализация/поиск/замена/комментарии/привязка к сцене); ❌ табличный редактор реплик/локов; ❌ предпросмотр «как в игре» в рантайме; ❌ тулзы перевода/экспорта строк |
| UX/UI Designer | `ui_core` (dock/immediate/draw list), `ui_text` (TTF + bitmap fallback), `ui_dock_ui`, `ui_hud`, `ui_hud_anim`, `ui_node_editor`, `ui_render`, `font.rs`, `ui_ga` | ❌ визуальный UI-дизайнер/инспектор экранов, привязка событий; ❌ редактор тем/стилей/9-slice/атласов; ❌ доступность (screen reader, масштаб/DPI, контраст-темы); 🟡 только клавиатура+мышь, нет touch/gamepad-навигации; ❌ RTL/сложные скрипты (bidi/Indic/Arabic) |
| 3D Environment/Prop Artist | `mesh_edit.rs` (правки меша), `mesh_import.rs`/OBJ, `fbx.rs` (импорт), `native_asset.rs`, `lod.rs`, `image.rs` (PNG/BMP/TGA), `material.rs`, `baking.rs`, `pack.rs` | ❌ **свой GA-DCC (утверждённая фича)**: моделинг/скульпт/retopo/UV/покраска/нормал-бейкинг/GA-деформеры в UI (внешние форматы — мост для легаси); ❌ DCC-моделинг/скульпт/retopo/UV/текстуры-покраска/нормал-бейкинг; ❌ FBX/glTF/USD/Alembic экспорт и glTF импорт; ❌ EXR/HDR/JPG; ❌ редактор материалов/шейдеров в редакторе; ❌ drag&drop импорт/авто-переимпорт/зависимости; ❌ LOD UI |
| Character Artist | `skeleton.rs`, `skinning.rs` (4→8), `fbx_rig.rs`, `morph.rs`, `native_asset.rs`, `collision3d.rs`; GA/CGA-деформеры | ❌ свой GA-DCC скульпт/UV/текстуры/морфы (встроенный GA-Blender — утверждённая фича); ❌ экспорт FBX/анимации (внешние форматы — мост); ❌ редактор морфов/весов/липсинка; ❌ одежда/ткань production (только R&D `cga_deform`/`cga_tissue`); ❌ проверка деформаций в UI |
| Technical Artist | GA/PGA/CGA (`ga*`, `cga*`), `shader.rs`, `shader_dsl.rs`, `material.rs`, `render.rs` (lights, planar reflection, DQ skinning), `platform_gl.rs`, `ga_backend` (CUDA/PTX, CPU fallback), `platform_cuda.rs`, `platform_hsa.rs`, `platform_vulkan.rs` (benchmark-only) | ❌ редактор материалов/шейдерного графа/PBR-превью; ❌ VFX-граф/частицы-редактор; ❌ профилирование GPU/RAM в UI; ❌ пайплайн-скрипты (Python/Blueprint-аналог); ❌ tiling/instancing/GPU-driven рендер; 🟡 GA-бекенд реально работает CUDA, AMDGPU — только typed skeleton; SPIR-V не цель |
| Rigger | `skeleton.rs` (256 суставов), `skinning.rs` (8), `ik_chain.rs` (FABRIK/CCD + T-078 two-bone/aim/spring в работе), `animation_controller.rs`, Rigging workspace (assign/paint/normalize/auto/лимиты/превью), `fxb_rig` | ❌ полноценный Control Rig/констрейнты в UI; ❌ IK-цепочки/лимиты в UI; ❌ ретаргет UI; ❌ тест деформаций/веса в реальном рендере с сеткой; 🟡 IK T-078 в работе |
| Animator | `animation.rs` (клипы/треки/события/slerp), `animation_controller.rs` (state machine/layers/animation masks/root motion/sockets/NLA), `animation.rs` + `morph.rs`, `ga_animation` | ❌ **Animation workspace**: таймлайн/dope sheet/curve editor/клипы/блинды/события/стейт-машина; ❌ Play animation в редакторе; ❌ экспорт анимаций; ❌ липсинк/facial; ❌ motion matching; 🟡 IK/морфы только API |
| VFX Artist | `particles.rs` (CPU-частицы, эмиттеры), `render.rs` (point lights, planar reflection), `shader.rs`/`shader_dsl.rs`, `ga_backend` CUDA | ❌ редактируемые GPU-частицы/VFX Graph/Niagara-аналог (спрайты/трейлы/риббоны/меши/декали/дым); ❌ редактирование частиц в редакторе; ❌ световые/теневые VFX; 🟡 только CPU-частицы и простые эффекты |
| Lighting/Cinematic Artist | `render.rs`/`platform_gl.rs` (point lights 16, directional light, planar reflection), `shader.rs`, `ga_lighting.rs` (тени/окклюдеры/пробы API), `native_scene.rs` (sky/fog/lighting), `third_person_camera.rs`, `cga_gpu.rs` (analytic CGA) | ❌ редактор сцены/света/тумана/неба; ❌ Lumen/GI/lightmass-аналог, shadow maps/CSM/SSAO/SSR/bloom/tonemap/цветокоррекция; ❌ Sequencer/камерные треки/рендер-пас для катсцен; ❌ HDR/EXR; 🟡 свет и отражение есть в ядре/API, не в UI |
| Material/Shader Artist | `material.rs` (MaterialDesc, параметры, textures, JSON), `shader.rs` (GLSL120/330, reflection, PBR-поля?), `shader_dsl.rs` (парсер/типы/функции), `platform_gl.rs`, `baking.rs`, `shader.rs` skinning | ❌ Material Editor/Shader Graph UI; ❌ PBR/IBL/наборы карт (albedo/normal/rough/metal/ao/emissive) в рендере; ❌ превью материалов на меше в редакторе; ❌ горячая компиляция/ошибки шейдеров в UI; ❌ библиотека материалов/ассет-стор |
| UI Artist | `ui_core`/`ui_text`/`font`/`ui_render`/`ui_hud`/`ui_hud_anim`/`ui_immediate`/`ui_dock*`; `image.rs` PNG | ❌ UI-редактор/раскладки/компоненты; ❌ 9-slice/атласы/аннимации; ❌ UI-локализация/шрифтовая политика; ❌ экспорт UI-китов; 🟡 2× растровые атласы TTF + bitmap fallback (RU) |
| Composer/Audio Designer | `audio.rs` (AudioSpec/AudioBuffer), `audio_asset.rs` (WAV), `audio_graph.rs` (Bus/processor), `audio_nodes.rs` (генераторы/фильтры), `dsp.rs`, `audio_bridge.rs`, `spatial.rs` | ❌ Audio workspace/DAW-подобный секвенсор/таймлайн; ❌ MIDI/нотная запись; ❌ OGG/MP3/opus/FLAC декодеры (zero-deps свои); ❌ стриминг музыки; ❌ sampler/секвенсор событий; ❌ редактор шин/микшера/снапшотов/FX-цепочек в UI; ❌ голос/липсинк-пайплайн |
| Audio Implementer/Mixer | `audio_graph.rs` шины/gain/mute/solo, `audio_bridge.rs`, `spatial.rs`, `platform_wasapi/alsa`, CLI render-audio | ❌ редактор аудиографа в редакторе; ❌ метрики/анализаторы (LUFS/спектр); ❌ приоритеты/лимиты голосов; ❌ события/триггеры из сценария в звук; ❌ многоканальные форматы/амбисоника |
| Video/Motion/Compositor | `image.rs` PNG/BMP/TGA, `cga_showcase`/`cga_beer` (рендер-секвенции PNG), `profile`; экспорт PNG | ❌ видео-декодер/энкодер (H.264/HEVC/AV1/ProRes/WebM), NLE/таймлайн/переходы/композит; ❌ EXR/HDR/цветоуправление/OCIO-подобное; ❌ motion-graphics анимация камер/слоёв; ❌ рендер-ферма/очереди; ❌ секвенсор катсцен |
| Live Visual/VJ/Installation | `headless`/`platform_gl`/`native` real-time окно, `audio_graph`, CUDA/GA backend, камеры | ❌ show-control (MIDI/OSC/DMX/Art-Net), синхронизация нескольких экранов/nDisplay, генеративные пресеты/плейлисты, запись/стриминг; ❌ сетевой синк времени (только platform_time) |
| XR/Interactive Media Developer | `platform_win32/x11`, `input.rs`, `third_person_camera.rs`, `cga_gpu`/CUDA | ❌ OpenXR/VR/AR, 6DoF-контроллеры/трекинг, стереорендер, композитор слоёв, foveated rendering/производительность VR; ❌ мобильные платформы и Metal/Vulkan-рендер (Vulkan отвергнут только как GA-бекенд, но графического Vulkan/Metal пути нет) |
| Simulation/Digital Twin Engineer | `physics.rs` (rigid bodies/constraints), `collision3d.rs`, `native_scene/environment_kit`, `render`, `ga_backend`, `cga_tissue` R&D | ❌ импорт CAD/IFC/glTF/USD; ❌ детерминированный large-scale simulation/GPU physics; ❌ телеметрия/данные/графики в UI; ❌ scripting/API для сценариев (Rust API только); ❌ экспорт видео/данных |
| Gameplay Programmer | `nodes.rs`, `execution.rs` (бюджеты/песочница), `dsl.rs` (DSL-рантайм), `game.rs` (2D entity/scene), `runtime.rs`, `net.rs` (game replication), `save`? (NativeScene location save) | ❌ полноценный фреймворк геймплея (компоненты/системы/инвентарь/квесты/способности/сохранения игры); ❌ визуальный Blueprint-граф; ❌ скриптовый язык с hot-reload/отладчиком (DSL примитивен); ❌ Play mode; ❌ сохранения/загрузки состояния игры |
| Engine/Core Programmer | 106 модулей, `platform_*`, `resource.rs`, `assets.rs`, `pack.rs`, `compress.rs`, `ogon.rs`, `json.rs`, `native_*`, `execution.rs`, `plugin.rs`, `profile.rs` | ❌ ECS/параллельный планировщик? (есть execution sandbox, но не ECS), ❌ hot-reload ресурсов, ❌ undo/redo ядра вне редактора, ❌ сериализация/версионирование всех форматов (часть JSON, часть OGON), ❌ крэш-репортинг/диагностика; 🟡 GA-бекенд реальный CUDA |
| Graphics Programmer | `render.rs`/`platform_gl.rs`/`headless.rs`/`shader.rs`/`shader_dsl.rs`, planar reflection, lights, DQ skinning (8 влияний), CUDA analytic renderers (`cga_gpu`, `cga_showcase`, `cga_beer`), `lod.rs` | ❌ современный PBR/IBL, карты теней/CSM, SSAO/SSR/bloom/tonemap/TAA, инстансинг/GPU-driven, compute-пайплайн растра, Vulkan/Metal/DX (осознанно OpenGL + CUDA), профилировщик GPU; 🟡 тени/окклюзия есть в `ga_lighting` API, не в рендере; 🟡 CUDA-путь реален, AMDGPU — каркас |
| Tools/Pipeline TD | CLI (`main.rs`: import/pack/bake/OGON/GA/validate/convert/run-ga), `examples/editor`, `ogon`, `baking.rs`, `factory.rs`, `assets.rs`, `plugin.rs` | ❌ drag&drop импорт/авто-реимпорт/зависимости/ассет-браузер с превью; ❌ встроенный скриптовый API (Rust только) / Python-подобный; ❌ плагины-DLL/скриптовые расширения; ❌ шаблоны проектов; ❌ CI-шаблоны/сборка проекта из редактора |
| Network Programmer | `collab.rs` (LAN co-op редактора, v4 token/invite, rate-limit/audit), `net.rs` (game replication), `net_sim.rs` (latency/jitter/loss/dedup, T-290a), `platform_net.rs` (UDP/`local_ipv4_addresses`), `collab` ownership/lease | 🟡 LAN-редактор готов; ❌ интернет-relay/NAT traversal/облако; ❌ синхронизация ассетов/файлов проекта (только документ локации); ❌ merge офлайн-правок/CRDT-конфликты; ❌ голос/чат/комментарии в сессии; ❌ античит/rate-limit UI; ❌ матчмейкинг/лобби игра UI (net.rs API есть) |
| Audio Programmer | `audio.rs`/`audio_graph`/`audio_nodes`/`dsp`/`audio_bridge`/`audio_asset`/`spatial`/`platform_wasapi`/`platform_alsa` | ❌ стриминг/сжатые форматы, MIDI, VST/плагины (zero-deps — свой DSP-плагин-рантайм), граф-редактор аудио, анализаторы, многоканал/амбисоника, раут/сайдчейн; 🟡 базовая шина/процессоры есть |
| AI Programmer | — (нет AI-модуля) | ❌ всё: behavior tree/utility AI/GOAP/FSM-агенты, navmesh/navgrid/flow-field, steering/avoidance, perception, crowd, pathfinding, AI отладка/визуализация, NPC-расписания; ❌ нет NPC/врагов в редакторе |
| QA/SDET | Rust unit/integration тесты, `headless` smoke/profile, `native-render-check`, профилировщик `profile.rs`, CLI validate/lint | ❌ Play/Test-режим, запись/воспроизведение ввода, golden screenshot/скриншоты-регрессии в CI, спецификации тест-кейсов/трейсы, баг-репорты со снимками сцены; ❌ perf-бюджеты по платформам; ❌ фаззинг/автотесты геймплея |
| Build/Release Engineer | `cargo build`, `pack`/`bake`, CLI, MSRV 1.70, CI `.github/workflows/rust.yml`, `docs/RELEASE_READINESS.md`; нет релиз-сборщика | ❌ cook/упаковка проекта (3PAK/архив/инсталлятор), конфиги платформ/версий, символы/краш-репорты, подпись, обновления/патчи, релизный pipeline из редактора; ❌ Windows GPU runtime bundled?; ❌ автоматический changelog/лицензии |
| Localization Manager | `locale.rs`, `dialogue`/`ui` RU/EN, `ui_text` TTF+bitmap (RU), OGON строки | ❌ извлечение/импорт/экспорт строк (CSV/OGON), память переводов, псевдолокализация, проверка длины/переполнения UI, склонения/плюрализация, даты/числа, RTL/сложные скрипты; ❌ переключение языка без рестарта? (есть) |

## 4. Новая карта прорех (по системам движка, не по ролям)

### 4.1 Редактор/рабочие места (крупнейший разрыв)
- ✅ World/Location, Nodes, Rigging, Assets/Content, Diagnostics/Profiler/Console/Timeline, Story
  (базовый T-294c), Project Manager, LAN Session, Search Palette, Command History,
  RU/EN.
- ❌ **нет рабочих мест**: Materials/Shaders, Animation (Timeline/Dope Sheet/Curves/
  State Machine), Audio (AudioGraph/микшер/шины/секвенсор), VFX/Particles,
  Lighting/Atmosphere/Terrain, Play/Test, Code/DSL IDE, Build/Export/Cook,
  Localization, QA/Automation, UI Designer, Sequencer/Cinematics,
  Asset Store/Templates.
- 🟡 Story workspace — минимальный (нужен T-294c follow-up: переменные/условия/
  эффекты/квесты/локализация/привязка к миру/полноценный ввод/скролл).
- ❌ Нет DPI-масштабирования/системной типографики для больших мониторов
  (частично закрыто 2×-атласом и UI_SCALE 1.32× 02.01, но нужен DPI-aware
  масштаб от монитора и проверка 4K).

### 4.2 Критические пробелы ядра/движка
| Домен | Есть | Нет (прореха) | Приоритет |
| --- | --- | --- | --- |
| AI/NPC | — | поведение/навмеш/steering/perception/crowd/отладка | P1 |
| Рендер | OpenGL, света 16, planar reflection, DQ skinning, тени/пробы в `ga_lighting` API, CUDA analytic CGA | PBR/IBL, shadow maps, постобработка (bloom/tonemap/AA/SSAO/SSR), HDR, LOD/occlusion в рендере, инстансинг, Vulkan/Metal (не цель GA; OpenGL-only — ограничение), GPU-профилирование | P0/P1 |
| Материалы/шейдеры | `MaterialDesc`, `shader.rs`, `shader_dsl.rs` | PBR-материалы, карты normal/rough/metal/emissive/AO, редактор, библиотека/превью, hot reload | P0/P1 |
| Анимация | clips/tracks/events/slerp, controller (layers/masks/NLA/sockets), morph, IK (T-078), retarget API | UI-редактор анимации, экспорт, липсинк/facial, motion matching, ragdoll/констрейнты, физическая анимация | P0/P1 |
| Физика | rigid bodies/constraints (`physics.rs`), collision3d, character_controller, кинематика | суставы/ragdoll, транспорт/колёса, разрушения, ткань production (R&D), подводная/газ/жидкости, детерминированный мультимир | P1 |
| Аудио | PCM/WAV, граф/шины/процессоры/генераторы/DSP/spatial, WASAPI/ALSA | OGG/MP3/FLAC/Opus (свои декодеры), стриминг, MIDI/секвенсор, микшер/шина-FX UI, анализаторы, амтис/3D-аудио advanced, голос/липсинк, события из сценария | P1 |
| VFX/частицы | CPU `particles.rs`, simple param | GPU-частицы/спрайты/трейлы/риббоны/меши/декали/дым/огонь, VFX-граф/редактор, коллизии частиц | P1 |
| UI/UX | `ui_core/dock/immediate/hud/hud_anim/render/text/node_editor/ga`, TTF+bitmap | UI-дизайнер/инспектор, доступность/DPI/масштаб, touch/gamepad-навигация, RTL/сложные скрипты, анимации/переходы в редакторе, темы/9-slice | P1 |
| Геймплей | nodes/execution sandbox, dsl примитив, game.rs 2D scene, net.rs репликация | полноценный фреймворк сущностей/компонентов/систем, инвентарь/способности/квесты/триггеры, сохранение/загрузка игры, Play mode, визуальный граф | P0/P1 |
| Скриптинг/моды | `dsl.rs` (простые программы), `plugin.rs` (манифесты/валидация без загрузки), `execution.rs` sandbox | полноценный скриптовый язык/VM с hot-reload и отладкой, динамические плагины/моды (DLL/WASM/свой байткод), песочница прав, публикация модов | P1/P2 |
| Сеть | LAN co-op редактора (token/invite/rate-limit/net_sim), игровой net.rs/net_sim | интернет relay/облако, NAT traversal, синхронизация ассетов/файлов, merge конфликтов, чат/голос, лобби/матчмейкинг UI, античит/аудит UI | P1 |
| DCC/GA-Blender | `mesh_edit.rs`, `cga*`/`cga_tissue`/`cga_deform`, `baking.rs`, `material.rs`, `image.rs`, `skeleton/skinning/ik_chain`, `animation*` | **свой GA-DCC внутри движка (утверждённая фича)**: моделинг/скульпт/retopo/UV/покраска/текстуры/запекание/риггинг/анимация в UI на PGA/CGA/GA; внешние DCC — только мост для легаси | P0/P1 |
| Форматы/interchange (мост) | OGON (сцены/сценарий/GA/проект), FBX import, OBJ, PNG/BMP/TGA, WAV, JSON только внешний конвертер | FBX/glTF/USD/Alembic export+import, EXR/HDR/JPG, OGG/MP3, видео, импорт CAD, Blender live link, авто-реимпорт/зависимости — **вторично, для совместимости/легаси** | P1 |
| Сборка/релиз | Cargo, CLI pack/bake, CI gates, MSRV | cook/упаковка проекта, инсталлятор/архив, конфиги платформ, символы/краш-репорты, патчи/обновления, CI-шаблоны, автоматический changelog | P0/P1 |
| Локализация/i18n | RU/EN строки, OGON, TTF+bitmap | инструменты перевода/извлечения, псевдолокализация/проверка вёрстки, плюрализация/склонения/даты/числа, RTL/сложные скрипты, шрифтовые fallback-цепочки | P1 |
| Платформы | Windows (win32/WGL/WASAPI), Linux (X11/GLX/ALSA, не проверено WSL), CUDA; macOS stub | macOS (Cocoa/Metal/OpenGL), мобильные (Android/iOS), консоли, XR; GPU-рендер Metal/Vulkan/DX только OpenGL (осознанное ограничение; GA-бекенд — CUDA/AMDGPU) | P2/решение владельца |
| Тестирование/QA | Rust тесты (2400+), headless/native smoke, render-check, profiler | Play/record-replay, golden screenshots, баг-репорты со снимками, perf-бюджеты, тест-раннер геймплея, фаззинг | P1 |
| Мультимедиа/video | PNG-секвенции, CUDA-витрины, `image` | видео-кодеки/плеер/экспорт, NLE/композитинг, HDR/цвет, motion-graphics секвенсор, рендер-ферма, стриминг | P2 |
| Live/XR/Show | open window/GL, audio, CUDA | MIDI/OSC/DMX/Art-Net, nDisplay/мультиэкран, OpenXR/6DoF, стерео, live-запись | P2 |
| Документация/онбординг | README/ARCHITECTURE/OGON/SDK-доки в `docs/` | встроенная справка/туториалы/tooltips, шаблоны проектов/примеры, API-справочник из редактора, мастера создания ассетов/сцен/плагинов | P1 |
| Безопасность/лицензии/данные | zero-deps, sandbox, `T-009` лицензия не решена | отчёт о лицензиях/THIRD_PARTY, секреты, телеметрия (по решению — приватность), аудит зависимостей, подпись сборок | P1/решение владельца |

### 4.3 Сквозные продуктовые «пустоты»
1. **Нет Play/Test-режима** — ни редактор, ни сценарий/локация/аудио/граф
   нельзя прожить как игру из UI; это блокирует почти все роли (дизайнер,
   сценарист, QA, аниматор, аудио).
2. **Нет пайплайна ассетов** — импорт только CLI, нет dependency/reimport/
   превью/назначения/материалов; 3D/2D/аудио-контент нельзя вести из
   редактора.
3. **Нет встроенного GA-DCC** — моделирование/UV/текстуры/материалы/
   анимация/скульпт/риггинг-графика. Это **утверждённая стратегическая
   фича**: свой GA-Blender внутри движка на нашем мат-аппарате (PGA/CGA/GA),
   потому что внешние DCC даже с лучшим экспортом дают артефакты на границе
   ассет → движок. Внешние форматы/импорт — только мост для легаси, а не
   основа пайплайна; экосистему пишем свою.
4. **Нет продвинутого рендера для арт-продакшена** — PBR/IBL/тени/пост/
   HDR/цвет; OpenGL-путь достаточен для редактора/игр среднего уровня, но
   для «вау»/кинематики не хватает.
5. **Нет мультимедиа-пайплайна** — видео/EXR/композит/NLE/секвенсор не
   покрыты; витрины (CUDA CGA, beer) — рендер-секвенции PNG + внешний
   ffmpeg, не продуктовая подсистема.
6. **Нет командного слоя ревью** — LAN live-кооп работает, но нет
   комментариев/истории изменений/утверждений/прав файлов/задач; онлайн
   сессия пока «документ локации», не «проект».
7. **Нет AI/геймплейного фреймворка/сохранений** — движок пока «рендер +
   редактор + ассеты + GA/аудио-ядра», а не полноценная игровая платформа
   (GDD-персонажи/враги/квесты/состояния не собраны в рантайм-каркас).
8. **Нет масштабируемого платформенного рендера** — только OpenGL;
   Vulkan/Metal/DX не цели GA-бекенда (нативные CUDA/AMDGPU — отдельный
   вычислительный путь), но мобильные/консоли/XR без графического
   абстрактного слоя недостижимы.
9. **Нет системы скриптинга/плагинов исполняемой** — `dsl.rs`/`plugin.rs`
   есть как заготовки, но нет загрузки/исполнения пользовательских
   расширений/hot-reload/песочницы прав; кастомные узлы/инструменты
   требуют пересборки Rust.
10. **Нет онбординга/шаблонов/справочника** — новый пользователь не может
    начать проект без знания CLI/исходников.

## 5. Приоритизированный бэклог новых задач (T-317+)

> **Zero-soft-vendor:** все задачи ниже — на **собственные встроенные**
> системы 3Tone/Редактора (zero-deps, OGON/нативные форматы), а не обёртки
> над Blender/Maya/Houdini/DAW/аудиодвижками/анимационными пакетами/NLE.
> Внешние форматы/инструменты — только вторичный мост для легаси-ассетов.

Ниже — предлагаемые задачи по итогам карты (после feature freeze 02.01.2027
20:00 GMT+3 — дедлайн 21:00 минус 1 час, решение владельца; до этого —
только стабилизация релиза). Файлы/ТЗ — предварительно; T-338 оформлен в
`docs/tasks/T-338-ga-dcc.md`.

### P0/P1 — закрывают главные продуктовые пустоты
- **T-317 Asset Pipeline / Import UI**: drag&drop/файловый импорт FBX/OBJ/
  PNG/WAV в проект, авто-копирование в `assets/`, OGON-манифест ассетов,
  dependency graph, reimport/превью, назначение материалов/текстур;
  `examples/editor`.
- **T-318 Materials/Shader workspace**: редактор `MaterialDesc`/PBR-полей/
  текстурных слотов, превью на сфере/меше, валидация и горячая компиляция
  `shader_dsl`/`shader.rs`; PBR-шейдер/карты в `render.rs`/`platform_gl.rs`.
- **T-319 Animation workspace**: Timeline/Dope Sheet/Curve Editor, клипы,
  ключи/события/сокеты, state machine, превью в viewport, экспорт
  `AnimationClip` в native/OGON; `examples/editor`.
- **T-320 Audio workspace**: AudioGraph-редактор, шины/микшер/FX-цепочки,
  пресеты/WAV-импорт, предпросмотр/рендер, привязка событий сценария;
  `examples/editor`, `audio_graph.rs`.
- **T-321 Play/Test mode + Save/Load game**: запуск локации/сценария/аудио/
  графа из редактора, запись/воспроизведение ввода, сохранение состояния
  игры (свой формат OGON), отладочная консоль/профайлер; `runtime`/`game`/
  `examples/editor`.
- **T-322 Lighting/Environment/Terrain workspace**: свет/тени/туман/небо/
  вода/террейн-кисти/слои/скаттер в UI + обновление `render.rs`/`native_scene`.
- **T-323 Rendering production pass**: PBR/IBL, shadow maps, постобработка
  (tonemap/bloom/AA/SSAO), HDR/цветоуправление, LOD/occlusion/инстансинг,
  GPU-профилирование.
- **T-324 AI/NPC core**: навмеш/полигональная навигация (или grid/flow
  field), behavior tree/utility AI, perception, steering/crowd, отладка;
  новый `ai.rs`/`navmesh.rs`.
- **T-325 Physics production**: суставы/ragdoll, транспорт, разрушения,
  мягкие тела (перевод R&D `cga_tissue`/`cga_deform` в production после
  ADR), контакты/материалы.
- **T-338 GA-DCC (встроенный GA-Blender, утверждённая фича)**: свой
  процедурный 3D/2D-редактор внутри движка — моделинг/редактирование
  топологии на GA/CGA, скульпт/деформеры, UV-развёртка, покраска/текстуры/
  запекание, ретопология, LOD, риггинг/веса/IK, анимация, превью на
  собственном рендере; всё в OGON, без внешних DCC-артефактов. Развитие
  `mesh_edit`/`cga_tissue`/`cga_deform`/`baking`/`material`/`ik_chain`/
  `skeleton` в полноценное рабочее место.
- **T-326 Interchange (мост для легаси, вторично)**: glTF/glTF-export,
  FBX/анимация export, EXR/HDR/JPG, OGG/Opus-декодер (свой), видео-кодек/
  плеер (базовый), Blender bridge — только импорт/совместимость, не основа
  пайплайна.
- **T-327 Localization/Accessibility**: извлечение/импорт строк, псевдо-
  локализация, проверка переполнения, плюрализация/склонения/даты/числа,
  RTL/сложные скрипты, DPI/масштаб UI/шрифтовые fallback, доступность.
- **T-328 Build/Cook/Export**: сборка проекта в runtime-пакет, конфиги
  платформ/версий, инсталлятор/архив, символы/краш-лог, шаблоны CI,
  автоматический changelog/лицензии.
- **T-329 Co-op/Review 2**: комментарии/история ревизий/ревью-режим,
  права/роли проекта, синхронизация ассетов, relay/интернет (опционально),
  чат/голос, merge-политика OGON; UI состояния/лобби (T-290b).
- **T-330 QA/Automation**: Play-test сценарии, запись/повтор, golden
  screenshots, perf-budgets, bug-report снимки, тест-раннер; CI-шаблоны.
- **T-331 Scripting/Plugin runtime**: собственный скриптовый язык/VM или
  расширение `dsl.rs` (hot-reload, отладчик, ошибки), загрузка плагинов
  (WASM-подобный свой байткод/динамические библиотеки в platform_*.rs),
  песочница прав, шаблоны/публикация модов.
- **T-332 Story follow-up**: полноценный Story/Scenario IDE (переменные/
  условия/эффекты/квесты/локализация/поиск/замена/привязка к объектам/
  триггерам/Play-предпросмотр) — развитие T-294c.
- **T-333 VFX/Particles**: GPU-частицы/спрайты/трейлы/риббоны/декали/дым,
  VFX-редактор/пресеты, коллизии частиц.
- **T-334 Docs/Onboarding**: встроенная справка/туториалы/tooltips, шаблоны
  проектов/примеров, API-справочник, мастера создания ассетов/сцен/плагинов.
- **T-335 Multimedia/NLE/Show Control**: видео-таймлайн/композитор (PNG/
  видео-секвенции, оверлеи, переходы), Sequencer катсцен, MIDI/OSC/DMX/
  Art-Net, nDisplay/мультиэкран, XR/OpenXR (P2+).
- **T-336 Platforms**: macOS (Cocoa/Metal или OpenGL), mobile touch/Android/
  iOS, консоли (по решениям владельца), GPU-абстракция для Metal/Vulkan/DX
  (если владелец изменит решение по графическому бекенду; GA-бекенд остаётся
  CUDA/AMDGPU-native).
- **T-337 Core ECS/Gameplay Framework**: сущности/компоненты/системы,
  инвентарь/способности/квесты/триггеры/состояния, сохранения, детерминизм,
  фиксированный шаг; интеграция с net.rs и сценарием.

### P2 / R&D / после релиза
- HDR/ACES/OCIO-подобное цветоуправление; EXR-пайплайн.
- CAD/IFC/USD digital-twin импорт; GPU-физика/большие миры/стриминг.
- XR/стерео/VR-оптимизации; live-визуал/шоу-контроль.
- Motion matching/липсинк/facial/мокап; развитие GA-DCC до полного
  Blender-класса — **утверждённая стратегическая линия** (T-338), поэтапно:
  сначала процедурный моделинг/деформеры/UV/запекание/риггинг/анимация
  внутри редактора, затем расширение до скульпта/кистей/нод-материалов;
  внешние DCC — только мост для легаси, не замена своего пайплайна.

## 6. Честные границы и принципы
- 3Tone не пытается в одном релизе механически повторить
  Unreal+Blender+Ableton+Premiere, но **свой экосистемный слой пишем
  целиком**: ядро на другом мат-аппарате (PGA/CGA/GA), поэтому граница
  «внешний ассет → движок» — источник артефактов; **встроенный GA-Blender
  (свой DCC) — утверждённая фича**, а внешние DCC/форматы — только мост
  для легаси-импорта и совместимости. Это относится и к текстурам/материалам,
  анимации, аудио и рендер-пайплайну.
- Сильные стороны — **zero-deps Rust, GA-ядро (PGA/CGA), GA-мультибекенд
  (CUDA/AMDGPU), OGON, детерминизм, быстрый процедурный редактор, LAN-co-op**
  и собственные GA-инструменты (аналитический CGA-рендер, конформные
  деформации/ткань, GA-поля, процедурный GA-DCC).
- Приоритеты на ближайший цикл: **GA-DCC (T-338) + Asset Pipeline +
  Materials + Animation + Audio + Play/Test + PBR-постобработка +
  AI/Gameplay core + Localization/Accessibility + Build/Cook + Story
  follow-up**; Interchange/внешние форматы — как мост; всё остальное — после
  доказанной стабильности и по решениям владельца.
