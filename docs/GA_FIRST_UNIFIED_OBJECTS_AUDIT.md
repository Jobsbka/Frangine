# 3Tone — аудит GA-first и единых объектов проекта

Дата: 02.01.2027 13:40 GMT+3. Автор: Owner Agent.
Запрос владельца: проверить, все ли внесённые/проработанные системы работают как
**GA-first** инструменты, и проверить, держатся ли все системы как **единые объекты**
(например, сценарий из редактора должен сущностно привязываться к объектам в
проводнике проекта; это относится не только к редактору сценариев).

## 1. Критерии проверки

**GA-first (для пространственных/геометрических систем):**
- источник истины для поз/преобразований/геометрии — PGA3D/CGA3D/GA (`Motor`,
  `Pga3d`, `Cga3d`, `PgaFrustum`, `CgaRay/CgaSphere/CgaPlane`, `CgaDeformer` и т.п.);
- декартовы массивы/матрицы/кватернионы допустимы только на **явной границе**
  (GPU-буферы и GLSL, внешние glTF/FBX, 2D-растр/UV-пиксели) с конверсией и тестами;
- нет параллельного «второго» математического пути для тех же сущностей.

**OGON-first:** внутренние форматы и персистентность — канонический OGON; JSON —
только явный legacy/внешний мост (`convert-*`).

**Единые объекты проекта:**
- у сущности есть стабильный проектный идентификатор и тип;
- на неё можно сослаться из другой системы (ссылка, а не копия строки/индекса);
- есть реестр/граф объектов проекта, валидация ссылок (drift/dangling/rename/delete),
  и проводник проекта умеет показать/связать/открыть объект любого типа;
- сценарий/квест/скрипт/анимация/материал/аудио/VFX/видео и т.д. привязываются к
  одним и тем же объектам, а не к параллельным файлам с фиксированными именами.

## 2. Что уже проверено и подтверждено

- `cargo test --lib`: **3218 passed, 0 failed, 4 ignored** (базовая линия после
  восстановления; правки clippy не меняют поведение).
- `cargo test --example editor`: **238 passed, 0 failed**.
- Реальный GL: `pbr-render-check` — `rgba(38,229,89,255)` / `rgba(213,73,38,255)`;
  `particle-render-check` — GL 4.6 RTX 3060, 2 инстанса, 1 draw call, 80 байт.
- Реальный CUDA/PTX (RTX 3060): `cuda_grade` паритет max_abs_diff=0 (до фикса
  Filmic, пост-фикс требует повторного прогона), `cuda_particles` max_abs_diff
  ≤ 2.38e-7 на 65 536 частиц.
- Реальный WASAPI: `audio-play-check` (0 underruns), `audio-capture-check`
  (вход/loopback, реальные пики/пакеты).
- Статический аудит кода: форматы OGON/JSON, типы преобразований, реестры ID,
  ссылки между системами, пути сохранения, ручной разбор ключевых модулей.

Важно: существующие тесты проверяют **внутреннюю корректность** каждого модуля,
но не проверяют GA-чистоту границ и не проверяют сквозные ссылки между
подсистемами — эти пробелы выявлены ниже.

## 3. GA-first: фактический статус по системам

Легенда: ✅ GA-first; 🟡 частично (Motor/PGA только в части операций, остальное
декартово); ❌ декартово/кватернионное/пиксельное ядро без GA; ➖ не геометрия
(GA-first не применим, проверяем OGON-first и единые объекты).

| Система / модули | Статус | Факты |
| --- | --- | --- |
| Скелет, позы, IK, анимация (`skeleton.rs`, `animation.rs`, `animation_controller.rs`, `ik_chain.rs`) | ✅ | `Joint.rest_local/bind_world/inv_bind: Motor`; `Pose.local/world: Motor`; `Track::Motor` с `Motor::nlerp/slerp`; IK на моторах; комментарий animation.rs: «нет второго quaternion/matrix math path». |
| Риггинг/скиннинг/DAZ-DCC rig (`ga_dcc.rs` `DccRig`, `skinning.rs`) | 🟡 | Вход/IK/веса/деформы на `Pose`/`Motor`; GPU-вывод скиннинга использует `Quaternion`/`Mat4` как границу (39 упоминаний Quat), что приемлемо только как граница, но не оформлено как единый слой конверсии. |
| GC-сцена/запросы (`ga_scene.rs`) | ✅ | «Unified PGA-pose / CGA-geometry scene»: `SceneObject.pose: Motor`, `SceneShape`, `CgaFrustum`, CGA-запросы. **Но модуль не используется** в `native_scene.rs`, редакторе, `render.rs` или `game.rs` — фактически orphan-слой. |
| Нативная сцена/локация (`native_scene.rs`, `location_ops.rs`, редактор `Location`) | 🟡 | `NativeObject.transform: Motor`, `LocationOp::SetTransform` валидирует `Motor`, `location_ops` кодирует Motor. Но геометрия объектов — `KitModuleId`/`KitParams` (декартовы), коллайдеры/свет/террейн — `[f32;3]`; `NativeMaterial` — enum `KitMaterial`; нет связи с `ga_scene::Scene`. |
| GA-DCC mesh/UV/скульпт/запекание (`mesh_edit.rs`, `ga_dcc.rs`, `dcc_sculpt.rs`, `dcc_bake.rs`, `cga_deform.rs`) | ❌/🟡 | `MeshVertex.position: [f32;3]`, `uv: [f32;2]`, `normal: [f32;3]`; `polygon_normal`, нормали, скульпт (Laplacian smooth, flatten, pinch), UV-раскладка/растровый bake, `DccPrimitive` строят/меняют декартовы массивы. `Motor` применяется только в `transform_vertices_rigid`/риге/IK (точка конвертируется в `[f32;3]` обратно). У `cga_deform` есть CGA-деформер сферы, но разрез/часть операций — декартовы плоскости/массивы. |
| Физика/ragdoll (`physics.rs`, `ragdoll.rs`) | ❌ | `physics.rs`: `Vec3 = [f32;3]`, `Quat = [f32;4]`, собственные `v_add/v_dot/v_cross/q_rotate/q_integrate`, последовательный импульсный солвер. GA (`Motor`/`Pga3d`/`Cga3d`) не используется вообще. `ragdoll.rs` конвертирует `Motor` скелета в позицию/кватернион физики (`InvalidPoseTransform`), т.е. GA→декартов мост; обратной GA-модели нет. Дополнительно `PhysicsWorld` имеет только JSON (`to_json/from_json`), OGON-кодека нет. |
| Частицы/VFX (`particles.rs`, `cuda_particles.rs`, GL-renдер) | 🟡 | Эмиттер — `Motor` (позиция/направление спавна через `Motor::apply_point`/`transform_direction`), GPU render — инстансы. Но `Particle.position/velocity` — `[f32;3]`, интеграция и CUDA-ядро — декартовы f32. Для GPU-буфера это допустимая граница, но CPU-состояние не GA-объект. |
| Рендер/PBR/цвет (`render.rs`, `shader.rs`, `platform_gl.rs`, GLSL, `cuda_grade.rs`) | 🟡 | `Camera.pose: Motor`, `MeshAsset::transformed(&Motor)`; но view/projection/PBR-свет/материалы/шейдеры — `Mat4`/`[f32;3]`/GLSL vecs; `ColorGradeSettings` — скалярная цветокоррекция. Для GPU-границы это нормально, но нет формального «GA-scene → GPU buffer» слоя и нет единого объекта сцены. |
| Обмен glTF/FBX (`gltf.rs`, `fbx.rs`) | 🟡 | Внешний формат по спеке: `GltfNodeTransform::Matrix/Trs { rotation: quaternion }`, `node_world_transforms() -> [[f32;4];4]`; glTF-анимации конвертируются в `Track::Motor` (Motor::from_quaternion), но позы узлов остаются матрицами/TRS и не конвертируются в `Motor`/`NativeScene`. Граница допустима, но должна быть единым конвертером в объекты проекта. |
| Навигация/AI (`navgrid.rs`, `ai.rs`) | ❌ | `NavPoint`/`[f32;2]`, сетка, `FlowField.direction_at -> [f32;2]`, steering/углы/`AiValue::Vec2` — плоская евклидова математика; GA-типов нет. Для AI-степпинга можно использовать PGA2D/rotor-направления, но сейчас это второй математический путь. |
| Game 2D/Playtest (`game.rs`, `playtest_ui.rs`) | ❌ | `Vec2`, `Transform2D { position, rotation, scale }`, `integrate_positions` — плоская декартова кинематика; GA-first нет. (OGON для Scene/PlaytestState добавлен, JSON оставлен legacy.) |
| Video/NLE (`video.rs`, редактор) | ❌/➖ | 2D-растр/пиксельный композитор (top-left offset, scale, source-over, fade/crossfade), `VideoTransform` — пиксельные смещения/масштаб; GA-геометрии нет; это может быть допустимо как 2D-растр, но нужно зафиксировать границу и хотя бы единый объект «видео-проект/клип/медиа» в проекте. |
| Material graph / material library (`material_graph.rs`, `material.rs`) | ➖/❌ | Процедурные текстуры в UV `[f32;2]`/цветах; GA не применяется (текстурное пространство), но это отдельная система без связи с `MaterialLibrary`/сценой/редактором материалов: свой формат `3tone.material.graph`, свой `MaterialDesc`, `KitMaterial` в `NativeScene` — три несвязанных представления материала. |
| Аудио/MIDI/DAW/WASAPI (`audio_graph.rs`, `audio_nodes.rs`, `midi.rs`, `dsp.rs`, `platform_wasapi.rs`) | ➖ | Не геометрия, GA-first не применим; GA-акустика (`ga_acoustics.rs`) не подключена. OGON есть у `AudioPreset`/`DawProject`, но JSON-API `AudioPreset`/`Midi`/`AudioGraph` оставлены; редактора аудио/DAW, привязки к сцене/событиям/объектам нет. |
| Локализация (`locale.rs`, `lang.rs`, `story.rs` LocalizedText) | ➖ | Не геометрия; три независимых контура строк: статическая таблица `lang.rs` → `StringCatalog`, inline RU/EN в `ScenarioDocument`, UI-строки. Ключей/ID и сквозной привязки нет. |
| QA/Replay (`replay.rs`, `replay_ui.rs`, `main.rs`) | ➖ | Не геометрия; OGON `3tone.qa.replay` и diff есть; записи не привязаны к объектам проекта/локации/сценарию, редактор читает фиксированные `saves/replay.ogon`. |
| Сценарий/Story (`scenario.rs`, `scenario_runtime.rs`, `dialogue.rs`) | ➖/❌ | Логика не геометрия; OGON у ScenarioDocument есть, но у `DialogueGraph`/`DialogueState` (dialogue.rs) — только JSON-API; `ScenarioScene.location: Option<String>` — просто строка, проверяется только синтаксически (`validate_name`), не резолвится в объект проекта/локации. |
| Скрипты/плагины (`script_runtime.rs`, `plugin.rs`) | ➖ | OGON manifest/bundle; capabilities — строки; вход/выход скрипта — JSON-объект; события сценария `EmitEvent` не связаны с extension points плагинов; доступа к объектам проекта нет. |
| Сборка/упаковка (`pack.rs`, `cook`, `asset_pipeline.rs`, `assets.rs`) | ➖ | OGON `AssetManifest`/`cook/manifest.ogon`; `AssetId` выводится из пути файла, `dependencies` есть в схеме, но `scan_assets` оставляет его пустым; нет графа зависимостей объектов проекта. |
| Изображения/кодеки (`image.rs`, HDR/EXR) | ➖ | Не геометрия; OGON/бинарные форматы; связь с материалами/видео только через пути/handle, без объектных ссылок. |
| GA IR/граф/поля (`ga_field.rs`, `ga_operators.rs`, `runtime.rs`) | ❌/🟡 | GA-типизированные данные (`Pga3d`, `Motor`, `GaValue`, `GaField`) есть, но сериализация этих модулей — JSON (`to_json/from_json`), OGON-мост есть отдельно (`ogon_graph.rs`/`ga_backend`), т.е. не все GA-first артефакты OGON-first. |

Вывод по GA-first: **не все системы GA-first**. Полностью GA-first являются
скелет/позы/анимация/IK и (формально) `ga_scene`, но `ga_scene` не подключён.
Критические нарушения: **физика/ragdoll (❌)**, **GA-DCC mesh/UV/sculpt/bake (❌/🟡)**,
**AI/NavGrid (❌)**, **game/playtest (❌)**, а также декартовы границы рендера/glTF/частиц
без единого слоя конверсии.

## 4. Единые объекты проекта: фактический статус

### 4.1. `project.ogon` — это НЕ реестр объектов

`EditorModel::project_to_ogon` (`examples/editor/model.rs`) сохраняет только:
`@Project project` (schema, language, theme, workspace, dock, per-workspace layouts,
viewport) + `@Node` графа параметров + `connection` гиперрёбра. В нём **нет**
реестра объектов и ссылок на сцену/локации/сценарии/ассеты/материалы/DCC/анимации/
аудио/VFX/видео/локализацию/скрипты/реплеи/навсетки.

`persist_project_bundle_to` сохраняет рядом фиксированные файлы:
`project.ogon`, `scenes/location.native.ogon`, story (`scripts/...`),
`scenes/mesh.ga.dcc.ogon`, `scenes/animation.clip.ogon`, `saves/review.ogon` — но
это просто набор файлов, а не связанный граф объектов; остальные системы
(материалы-библиотека, manifest ассетов, локализация, replay, playtest, ragdoll,
аудио/DAW, VFX, видео, navgrid, плагины/скрипты) в бандл/реестр не входят.

### 4.2. Нет общего ID/ссылок между системами

- **AssetManifest** (`asset_pipeline.rs`): `AssetEntry.id: AssetId` вычисляется
  из относительного пути (`asset_id_from_path`), `dependencies` не заполняется
  сканером; манифест не знает о сценах/объектах/сценариях/материалах/скриптах.
- **Сценарий** (`scenario.rs`):
  - `ScenarioScene.location: Option<String>` — «Optional location/object binding id»,
    но валидируется только `validate_name` (формат `[A-Za-z0-9_.-]`), нигде не
    резолвится в `NativeScene`, объект или ассет; в редакторе Story `location`
    даже не заполняется (в `story.rs` создаётся `location: None`).
  - `DialogueCondition`/`DialogueEffect` работают только с переменными, флагами,
    предметами и `EmitEvent { name }`; нет действий/условий над объектами сцены
    (активировать/скрыть/переместить/проиграть анимацию/звук/VFX/выдать предмет
    объекту и т.п.), нет ссылок на ассеты/материалы/скрипты.
  - `StoryRuntime` (`scenario_runtime.rs`) — изолированное состояние сценария;
    `apply_event` только пишет в лог/события, не вызывает `script_runtime`
    extension points, не меняет `NativeScene`/`game::Scene`/анимации/аудио.
- **Редактор** (`examples/editor/model.rs`):
  - `OutlinerEntryKind` — локальные индексы/ID конкретного workspace:
    `SandboxObject/SandboxCamera/SandboxLight`, `LocationObject(usize)`,
    `SkeletonJoint(usize)`, `GraphNode(NodeId)`; нет записей для сценарных сцен/
    целей/диалогов, ассетов, материалов, анимационных клипов, ригов, VFX, аудио,
    видео, навсетки.
  - Выбор (`SceneSelection`) и панели (`StoryWorkspaceState`,
    `DccWorkspaceState`, `AnimationWorkspaceState`, `MaterialsState`,
    `LocalizationState`, `ReplayUiState`, `PlaytestUiState`) независимы; нет
    общего выделения/шины «выбранный объект проекта» и drag&drop/привязки.
  - Проводник проекта (Assets panel) показывает список файлов/манифест и
    выбирает путь строкой; он не показывает объекты внутри `.ogon` (сцены,
    объекты локации, сценарии, клипы, риги, материалы), не умеет связать их со
    сценарием/слотами/треками.
- **NativeScene** (`native_scene.rs`): `NativeObject.id: String` — локальный ID
  сцены; `material: Option<KitMaterial>` — enum, а не ссылка на `MaterialDesc`/
  `MaterialLibrary`; `module: KitModuleId` — не ссылка на AssetManifest;
  `NativeLight.id`/`NativeParticle.id` — локальные; нет проектного namespace/ID.
- **GA-DCC** (`ga_dcc.rs`, `mesh_edit.rs`, `dcc.rs`):
  - `DccDocument { id, name, mesh: EditableMesh }` — ID документа есть, но он не
    зарегистрирован в проекте и ни на что не ссылается; файл фиксирован
    `scenes/mesh.ga.dcc.ogon`;
  - `MaterialSlot { name, material_ref: Option<String> }` — «material_ref» это
    просто строка (путь/имя), без резолва в `MaterialLibraryEntry`/`MaterialDesc`
    и без валидации существования;
  - `DccRig` хранит `joint_count/weights/bind_mesh_fingerprint` (fingerprint
    привязывает к mesh), но в rig OGON нет полного определения скелета/ссылки
    на skeleton asset; редактор хранит скелет только в памяти/демо, отдельного
    skeleton-файла/объекта в проекте нет.
- **Анимация** (`animation.rs`, `anim_ui.rs`): `Track::Motor { joint: u16, keys }`
  адресует сустав по **индексу**, а не по ID/ссылке на скелет; `AnimationClip`
  не содержит ссылки на риг/скелет/меш и их версии/хэши; редактор хранит
  `scenes/animation.clip.ogon` отдельно от `mesh.rig.ogon`/DCC-документа; нет
  проверки соответствия клипа ригу.
- **Материалы** (`material.rs`, `material_graph.rs`, `native_scene.rs`,
  `render.rs`, `materials_ui.rs`): минимум четыре несвязанных представления:
  `MaterialDesc` + `MaterialLibrary` (файлы `assets/materials/*.material.ogon`),
  `MaterialGraph` (`3tone.material.graph`, свой кодек/бейк),
  `NativeMaterial`/`KitMaterial` enum в сцене, `render::Material` +
  `ResourceHandle` на GPU. Нет общего `MaterialId`/ссылок сцена/DCC-слот →
  материал библиотеки → GPU-ресурс. `MaterialGraph` вообще не подключён к
  редактору материалов/`MaterialLibrary` (UI только `MaterialDesc`).
- **Локализация** (`locale.rs`, `lang.rs`, `scenario.rs`): `StringCatalog` —
  экспорт статической таблицы `lang.rs`; `ScenarioDocument` хранит собственные
  `LocalizedText { ru, en }` inline; UI/подсказки — отдельные ключи `lang.rs`.
  Нет единого ключа/ID строки, на который ссылались бы UI, сценарий, диалоги,
  ассеты/предметы.
- **VFX/Аудио/Видео/NavGrid/Replay/Playtest**:
  - `ParticlePresetLibrary` (`3tone.vfx.library`), `AudioPreset`/`DawProject`
    (`3tone.audio.*`), `VideoProject` (`3tone.video.project`), `NavGrid`
    (`3tone.ai.navgrid`), `ReplayRecording` (`3tone.qa.replay`), `game::Scene`/
    `PlaytestState` (`3tone.game.*`) — самодостаточные OGON-объекты, но:
  - ни один из них не зарегистрирован в проекте, не имеет проектного ID,
    ссылки из сценария/локации/ассет-манифеста и UI-рабочего места (кроме
    replay_ui/playtest_ui с фиксированными путями `saves/*.ogon` и
    `scenes/game.ogon`); `VideoProject` ссылается на медиа строковым ключом
    `media: String`, не `AssetId`; `AudioPreset`/`DawProject`/частицы/навсетка
    вообще не имеют редакторских панелей.
- **Скрипты/плагины** (`script_runtime.rs`, `plugin.rs`): `PluginManifest`
  описывает extension points/capabilities строками; `ScriptRuntime::invoke_extension_point`
  вызывается только вручную/через CLI; `ScenarioDocument` `EmitEvent` не
  маршрутизируется в extension points и не имеет типизированной привязки к
  объектам; capability — только метаданные, нет проектных ссылок.
- **Playtest/Game** (`game.rs`, `playtest_ui.rs`): 2D-сцена `game::Scene`
  (`EntityId`, объекты/velocity) загружается из `scenes/game.ogon`; это не
  `NativeScene` и не `ga_scene`; `StoryRuntime`/локация/анимация/аудио в
  Playtest не входят; demo-сцена создаётся внутри UI и не сохраняется в
  проект как объект.
- **QA Replay UI**: читает `saves/replay.ogon` и `saves/replay_b.ogon` /
  `replay.compare.ogon`; запись не привязана к версии/ID сцены/сценария/объектов,
  нет ссылки из проекта.
- **Кэш/сборка** (`pack.rs`, `cook`): `cook/manifest.ogon` — список файлов, а не
  объектный граф; зависимостей сценарий→ассеты, клип→риг→меш, материал→текстуры
  нет (AssetManifest.dependencies не заполняется, cook не проверяет
  перекрёстные ссылки).

### 4.3. Итог по единым объектам

**Единой объектной модели проекта в 3Tone сейчас нет.** Есть набор
OGON-файлов/подсистем с локальными ID и фиксированными путями; сценарий не
может сущностно привязаться к объектам проводника/локации/ассетам, а проводник
не является проводником объектов проекта. Это системный архитектурный разрыв,
а не единичный баг.

## 5. Приоритетные исправления (P0/P1)

1. **T-339 — Project Object Registry (P0)**: единый OGON-документ
   `project.ogon` (или `project.objects.ogon` + ссылка из `project.ogon`) с
   `ObjectId` (стабильный UUID/deterministic id), `kind` (scene/location,
   scene.object, character, asset, material, material.graph, rig, skeleton,
   animation.clip, scenario, story.scene/objective/dialogue, audio.preset,
   daw.project, vfx.preset, video.project, navgrid, script/plugin, replay,
   locale.catalog, game.scene), `path`/`revision`/`content_hash`, `refs` и
   `metadata`; миграция сущностей из файлов в реестр; API resolve/validate/
   rename/remove с проверкой висячих ссылок; CLI/editor Object Browser.
2. **T-340 — Сценарная привязка к объектам (P0)**: заменить свободный
   `ScenarioScene.location: Option<String>` на `LocationRef`/`ObjectRef`,
   добавить типизированные условия/эффекты над объектами (`ObjectActive`,
   `ObjectProperty`, `SetObjectTransform`, `PlayAnimation`, `PlayAudio`,
   `EmitVfx`, `GiveAsset`/`ItemRef`, `TriggerScript`), валидировать ссылки по
   реестру, визуализировать в Story UI (+ picker из Outliner/Assets), связать
   `EmitEvent` с `script_runtime` extension points и runtime-событиями
   playtest/локации.
3. **T-341 — GA-first нормализация (P0)**: перевести `physics.rs` и `ragdoll.rs`
   на PGA3D/CGA (или ввести единый слой `Motor`↔PGA-состояние и убрать
   параллельный `Quat`-путь как источник истины), добавить OGON-кодек физики;
   перевести геометрическое ядро GA-DCC (`EditableMesh`/`MeshVertex`/
   `DccPrimitive`/sculpt/bake/UV) на GA/CGA-представление с явным GPU/растровым
   boundary; перевести NavGrid/AI на PGA2D/rotor-направления и `Motor`/PGA-позы;
   определить единый boundary-конвертер GA↔GPU/glTF/FBX (не размазывать
   Mat4/Quat по системам). Зафиксировать политику в ARCHITECTURE/GA_DIRECTIONS.
4. **T-342 — Единая сцена (P0/P1)**: свести `ga_scene::Scene`,
   `native_scene::NativeScene`, `game::Scene` и viewport к одной модели
   объекта/позы (GA-first), либо явно определить `NativeScene` как
   GPU/редакторное представление `ga_scene` через конвертер; `ga_scene`
   должен использоваться в редакторе/рендере, а не быть orphan-слоем.
5. **T-343 — Материалы как объекты (P1)**: единый `MaterialId` в реестре;
   `MaterialDesc`/`MaterialGraph`/`NativeMaterial`/GPU-`Material` ссылаются на
   один объект; `MaterialLibrary` и `MaterialGraph` интегрировать в редактор
   и сцену; `MaterialSlot.material_ref` → `ObjectRef<Material>`.
6. **T-344 — Анимация/риг как объекты (P1)**: `AnimationClip` хранит
   `SkeletonRef`/`RigRef` (ID + hash/версия); `Track::Motor` адресует сустав по
   стабильному ID/пути, а не только индексу; проверка совместимости при
   загрузке/сборке; Animation UI показывает/выбирает связанный риг.
7. **T-345 — Единая локализация (P1)**: строковые ключи как объекты/`StringId`,
   ссылки из UI, сценария, диалогов, предметов; `StringCatalog` как источник
   истины; merge/import/QA в редакторе.
8. **T-346 — Интеграция VFX/Audio/Video/NavGrid/Replay/Script в объектную
   модель (P1)**: зарегистрировать их OGON-объекты в реестре, связать с
   ассетами/сценой/сценарием, добавить рабочие места редактора (VFX/Audio/DAW/
   Video/NavGrid), заменить строковые `media`/`material_ref`/событийные имена
   на `ObjectRef`/ID и проверять ссылки в `cook`/`validate`.
9. **T-347 — OGON-first остатки (P1)**: `physics.rs`, `dialogue.rs`,
   `ga_field.rs`, `ga_operators.rs`, `runtime.rs`, `ui_hud.rs`, `ui_core.rs` —
   перевести внутреннюю персистентность на OGON (JSON оставить только в явных
   `convert-*`/legacy API), проверить, что все `.ogon`-объекты имеют
   канонический формат/валидацию и не смешиваются с JSON.
10. **T-348 — Проводник проекта и навигация (P1)**: единый Project Explorer по
    реестру (все типы объектов, фильтры/поиск/иконки/типы/ссылки), переход
    «объект → сцена/сценарий/материал/клип/ассет/код», drag&drop привязки,
    отчёт «кто ссылается» и «на что ссылается», блокировка удаления/переименования
    при висячих ссылках.

## 6. Что нельзя считать выполненным до T-339..T-341

- Нельзя называть системы «GA-first» только потому, что где-то используется
  `Motor`: `physics`, `mesh_edit`, `dcc_sculpt`, `dcc_bake`, `navgrid`, `ai`,
  `game`, `video` имеют собственные декартовы/пиксельные математические ядра.
- Нельзя считать сценарий «привязанным к проекту», пока `location` — свободная
  строка, а `EmitEvent`/эффекты не адресуют объекты реестра.
- Нельзя считать ассеты/материалы/риги/клипы/аудио/VFX/видео едиными
  объектами, пока они живут в раздельных файлах с локальными ID/индексами и
  фиксированными путями без реестра и проверки ссылок.
- Закрытие CJM-стадий/ролей должно проверять именно наличие сквозного
  объектного графа и GA-first границ, а не только наличие модуля с unit-тестами.
