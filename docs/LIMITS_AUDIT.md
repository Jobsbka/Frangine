# 3Tone — аудит dev-ограничений редактора и движка

Дата: 01.01.2027 20:25 GMT+3.
Цель: отделить **инженерные пределы безопасности** (NaN/Inf, переполнения,
размеры файлов, глубина парсинга, anti-DoS — их не убираем, только
документируем/конфигурируем в разумных пределах) от **искусственных
dev/art-лимитов**, которые мешают продакшн-контенту и командной работе.

## 0. Критично прямо сейчас (до LAN co-op)

- `collab.rs`: `MAX_SNAPSHOT_BYTES = 48 * 1024` (Welcome/Snapshot в одном
  UDP-пакете), `MAX_DATAGRAM_SIZE = 65_507`, `location_ops.rs`:
  `MAX_RESET_SNAPSHOT_BYTES = 48 * 1024`, хотя `MAX_LOCATION_SNAPSHOT_BYTES
  = 4 MiB`. Реальная локация «Двор у Прохода» (102 объекта) в JSON —
  ~139 КБ; OGON-сцена легко превысит 48 КБ. **Гость не сможет получить
  снапшот/ResetScene большой локации**. Нужно: поднять лимит до 4 MiB и
  слать снапшоты чанками (или сжать LZ + чанки) поверх UDP; тест на
  реальной сцене >48 КБ. Задача T-295 (после T-293, до T-288).
- `platform_net::MAX_DATAGRAM_SIZE` 65 507 — физический предел UDP; чанки
  обязательны для больших snapshot.

## 1. Риггинг / скелет / скиннинг

| Место | Лимит | Оценка |
| --- | --- | --- |
| `skinning.rs` | `MAX_INFLUENCES = 4`, `MAX_RAW_INFLUENCES = 1024`, `MAX_VERTICES = 1_500_000` | 4 влияния — GPU-стандарт, но редактор разрешает 8; несостыковка; нужен 4/8 конфигурируемо (массивы/JSON/шейдер) |
| `skeleton.rs` | `MAX_JOINTS = 64`, `MAX_JOINT_NAME_LEN = 128` | **мало** для современных персонажей (100–300+ суставов); поднять до 256/512 или конфигурируемо |
| `examples/editor/rigging.rs` | `MAX_JOINTS = 256`, `MAX_INFLUENCES = 8`, `MAX_WEIGHTED_VERTICES = 1_000_000`, `MAX_PREVIEW_FILE_BYTES = 64 MiB` | редактор обещает больше, чем принимает движок; привести к одному контракту |
| `native_asset.rs` | `MAX_NATIVE_JOINTS = MAX_JOINTS` (64), `MAX_NATIVE_ANIMATIONS = 64`, tracks 1024, keys/track 65 536, materials 256, submeshes 1024, string 128, metadata value 512 | поднять joints минимум 256; остальное сверить |
| `animation.rs` | `MAX_TRACKS = 1024`, `MAX_KEYS_PER_TRACK = 65_536`, `MAX_CLIP_NAME_LEN = 128`, `MAX_RETARGET_MAPPINGS = MAX_JOINTS` | ключи/клипы поднять (1M/256), retarget — от joints |
| `animation_controller.rs` | states 64, transitions 256, layers 8, blend 16, params: bool 32 / float 32 / trigger 16, events 64, sockets 16, NLA strips 256, names 128 | **мало** для сложных персонажей: states/params/sockets поднять в 4–8× или конфигурируемо |
| `ik_chain.rs` | joints 2..64, iterations 4096 | joints от `MAX_JOINTS`; iterations — предохранитель |
| `morph.rs` | targets 64, name 64, vertices 100 000, sparse deltas/target 100 000 | targets 64 → 256; vertices → 1.5M; name → 128/256 |
| `ga_animation.rs` | `MAX_KEYFRAMES = 4096` | мало для длинных клипов; поднять/конфигурируемо |
| `fbx_rig.rs` | influences total 16M, control points 4M, bind check 1e-4 | это safety-пределы, ок |

## 2. Локация / окружение / сцена

`environment_kit.rs` (наследуется `native_scene.rs`):

| Лимит | Значение | Оценка |
| --- | --- | --- |
| `MAX_KIT_OBJECTS` | 1024 | мало для крупных уровней → 16k+ с бюджетом производительности |
| `MAX_KIT_LIGHTS` | 64 | ок для forward, но hard-cap; 256 или конфиг |
| `MAX_NATIVE_PARTICLES` / `MAX_KIT_PARTICLES` | 128 | **мало** (particles.rs умеет 65 536) → 1024+ |
| `MAX_WATER_BASINS` | 16 | → 64+ |
| `MAX_DYNAMIC_MODULES` / `MAX_DYNAMIC_SLOTS` | 96 / 24 | → 512 / 128 |
| `MIN/MAX_PARAMS_SCALE` | 0.2 .. 8.0 | **тесный artistic range**; → 0.01 .. 1000 или per-project |
| `MAX_PARAMS_GLOW` | 4.0 | → 64/без верхнего (кроме non-finite) |
| `MIN/MAX_TEXTURE_SIZE` | 8 .. 256 | процедурные текстуры 256 — мало → 1024/2048 |
| `MAX_SUBDIVISIONS` | 64 | → 256 |
| `MIN/MAX_TERRAIN_RESOLUTION` | 4 .. 128 | **мало** для рельефа → 1024/2048 |
| `MIN/MAX_TERRAIN_SIZE` | 2 .. 256 | 256 м — мало → 16 384 или per-project |
| `MAX_TERRAIN_HEIGHT_SCALE` | 32.0 | → 1024 |
| `MAX_TERRAIN_TERRACES` | 12 | → 64 |
| `MAX_TERRAIN_PATHS` | 8 | → 32 |
| `MAX_TERRAIN_BIOMES` | 16 | → 64 |
| `MAX_SKY_STARS` | 4096 | → 65 536 |
| `MIN/MAX_SKY_DOME_RADIUS` | 8 .. 512 | → 1 .. 16384 |
| `MIN/MAX_SKY_MOON_SIZE` | 0.01 .. 0.6 | → 0.001 .. 8.0 |
| `MIN/MAX_REFLECTION_RESOLUTION` | 64 .. 2048 | 2048 ок; 4096 опционально |
| `MAX_ID_CHARS` | 96 | → 128/256 |
| `MAX_MODULE_VERTICES` / `INDICES` | 65 536 / 196 608 | для крупных модулей → 1M/4M |
| `MAX_KIT_TOTAL_VERTICES` / `INDICES` | 1.5M / 4.5M | для больших сцен — поднять/конфиг + бюджет |
| `native_scene.rs` | materials 128, lights=64, particles=128, waters=16, dynamics=96, name 128, JSON 4 MiB/200k узлов | materials → 1024; остальное от environment limits; JSON-лимит только для импорта |

`examples/editor/location_scene.rs`: `MAX_LOCATION_PARTICLES = 2048` —
конфликтует с движковыми 128; привести к одному источнику истины.

## 3. Редактор (оболочка / граф / контент / история)

| Место | Лимит | Оценка |
| --- | --- | --- |
| `examples/editor/model.rs` | `MAX_PROJECT_NODES = 512`, `MAX_PROJECT_LINKS = 2048` | **мало** для реальных графов → 16k/64k или конфиг |
| `model.rs` | `MAX_CONTENT_SCAN_ENTRIES = 512` | браузер обрезает папку >512 файлов → ленивый скан/пагинация |
| `model.rs` | `MAX_GLOBAL_SEARCH_RESULTS = 10` | поиск показывает только 10 → пагинация/полный список |
| `model.rs` | `MAX_RECENT_PROJECTS = 8` | → 16/32 |
| `command_history.rs` | `MAX_HISTORY_ENTRIES = 128`, batch depth 32, batch ops 1024 | 128 отмен — **мало** для левел-дизайна → 512/1024 с memory-budget |
| `viewport.rs` | шаги snap 0.25 м / 15° / 0.05 | не лимит, но жёстко зашито; сделать настраиваемым |

## 4. Редактируемая сетка / ассеты / FBX

| Место | Лимит | Оценка |
| --- | --- | --- |
| `mesh_edit.rs` | vertices 65 536, faces 131 072, edges 262 144, face verts 64, undo 256, material slots 32, name 64, ref 256, batch commands 64 | **65k вершин — тесно** для детальных моделей; поднять/конфиг (native asset уже 1.5M) |
| `native_asset.rs` | vertices 1.5M, indices 8M, materials 256, material params 64, textures 32, submeshes 1024, metadata 256×512 | textures 32 → 64/128; string 128 → 256 |
| `fbx.rs` | file 256 MiB, meshes 64, materials 256, models 4096, skins 64, clusters/skin 256, weights 1M, anim stacks 64/layers 16/channels 1024/keys 1M, blend shapes 64/channels 256/targets 256, names 128, array 128 MiB | `cat.fbx` уже 202 МБ — **впритык к 256 МБ**; meshes 64/anim stacks 64/low keys — поднять (file → 2GB или потоково) |
| `assets.rs` | asset 512 MiB, mounted packs 64, mesh limits derived | ок как safety; packs → 256 |
| `image.rs` | dim 16 384, decoded 256 MiB, input 512 MiB, PNG chunks 16k | safety, оставить |
| `font.rs` | 64 MiB, glyph points 100k, composite depth 8, kern pairs 100k, raster 16k/16.7M px | safety, оставить |

## 5. Материалы / рендер / свет / акустика

| Место | Лимит | Оценка |
| --- | --- | --- |
| `material.rs` | name 128, params 64, textures 16, JSON 256 KiB | textures 16 → 32/64; params 64 → 256 |
| `render.rs` | `MAX_RENDER_POINT_LIGHTS = 8`, particle batch 65 536 | 8 point lights на проход — **мало** для сцен → 16/32 или clustered; particle batch ок |
| `platform_gl.rs` | `MAX_CACHED_PROGRAMS = 64` | при многих материалах/шейдерах — кэш мал → 256/LRU |
| `ga_lighting.rs` | lights 16, occluder triangles 2048, spheres 256, probe samples 512, shininess 1..1024, intensity 1e6, shadow distance 1e6 | occluder/probe/triangles — поднять/конфиг; shininess 1024 → 4096+ |
| `ga_acoustics.rs` | triangles 1024, vertices 4096, reflections 4 (default 1), paths 128 (default 16), candidates 4096/65536, min distance 0.1 | **мало** для реальных локаций; поднять/конфиг |
| `cga_deform.rs` | vertices 16 384, triangles 32 768, edges 65 536, iterations 64 | R&D-лимиты; поднять при переводе в прод |

## 6. Аудио / диалоги / DSL

| Место | Лимит | Оценка |
| --- | --- | --- |
| `audio_asset.rs` | WAV 64 MiB, sample rate 1..192k, channels 1..8, block 4..4096 | 64 MiB (~5–6 мин stereo 48k) — **мало** для музыки → стриминг/512 MiB; channels 8 (7.1) → 16/32 ambisonics |
| `audio_graph.rs` | stages 256, mixer 64, path 1024, buses 32, bus depth 8, bus name 64, bus gain 64 | buses 32 → 128, depth 16, mixer 256 |
| `audio_nodes.rs` | mixer 256, clip 30 мин @48k, osc amp 16, gain 64 | clip 30 мин ок; amp/gain — safety |
| `audio_bridge.rs` | stages 256, mixer 64, path 1024 | синхронизировать с audio_graph |
| `audio.rs` | sample rate 384k, channels 64, block 16 384, buffer 48M frames | safety, оставить |
| `dialogue.rs` | nodes 1024, choices 16, lines 32, text 2048, condition depth 16, effects 32, variables/flags/items 1024, name 128 | **мало** для сценариста/больших диалогов: nodes → 16k, choices 64, lines 128, text 8192, vars/flags/items 16k |
| `dsl.rs` | source 64 KiB, tokens 8192, statements 1024, identifier 64, string 4 KiB, depth 64, aliases 256 | Developer IDE потребует больше: 1 MiB/64k/16k/128/16 KiB/128 |
| `shader_dsl.rs` | source 256 KiB, tokens 16 384, nesting 64, items 1024 | поднять items/tokens при росте шейдеров |
| `execution.rs` | default graph 4096 nodes/16 384 links/65 536 outputs; hard limits 1M/4M/16M; kernel calls 100M; wall 24h | defaults поднять или per-project; hard limits оставить safety |

## 7. OGON / Collab / сеть

| Место | Лимит | Оценка |
| --- | --- | --- |
| `collab.rs` | payload 64 KiB, packet 65 549, peer name 64, workspace 128, selection 64×128, op 16 KiB, snapshot 48 KiB, peers 16, datagrams/poll 64 | **snapshot 48 KiB — блокер LAN-кооперации**; peers 16 ок для команды; op 16 KiB ок; см. §0 |
| `location_ops.rs` | op 64 KiB, reset snapshot 48 KiB, location snapshot 4 MiB | поднять reset snapshot до 4 MiB + чанки |
| `platform_net.rs` / `net.rs` | datagram 65 507 | физика UDP, не менять |
| `collab.rs` (T-293) | lease keys/ttl/limit, preview payload (план 4 KiB) | preview transform op ~десятки байт; лимит ок |

## 8. Принцип устранения

1. Не удалять safety-пределы (NaN/Inf, переполнения, размеры файлов/парсинга,
   лимиты пакетов/памяти) — оставлять как **hard safety ceiling**.
2. Ввести единый `Limits`/`ProjectLimits` (конфиг проекта/движка) с
   разумными дефолтами для продакшна и жёстким верхним потолком; один
   источник истины для editor/engine (сейчас 64/256 и 4/8 расходятся).
3. Хранить лимиты в OGON-метаданных проекта/ассета, валидировать при
   загрузке, показывать в UI при превышении (что именно и где поднять).
4. Для больших данных (сцена >48 КБ, WAV >64 МБ, FBX >256 МБ, тексты)
   переходить на чанки/стриминг/ленивую загрузку вместо простого поднятия
   одного числа.
5. Каждое изменение лимита — с тестами границы (ровно лимит/лимит+1),
   бенчмарк-смоуком и проверкой памяти.

## 9. Очередь задач по устранению

- **T-295 (P0, до T-288)**: чанкованный/сжатый snapshot в `collab.rs` +
  поднять `MAX_RESET_SNAPSHOT_BYTES` до 4 MiB; тест на сцене >48 КБ;
  иначе LAN-гость не подключится к реальной локации.
- **T-296 (P1)**: риггинг-контракт: joints 64→256/512 (skeleton,
  native_asset, retarget, IK, shader palette), influences 4/8
  конфигурируемо; убрать расхождение editor/engine; тесты/перф.
- **T-297 (P1)**: `ProjectLimits` + поднять artistic-диапазоны
  environment_kit (scale/glow/terrain/texture/objects/lights/particles),
  синхронизировать `MAX_LOCATION_PARTICLES`.
- **T-298 (P1)**: редактор/граф/история/поиск/контент: nodes/links,
  history 128→512+, content scan lazily, search pagination.
- **T-299 (P1/P2)**: mesh_edit/animation_controller/morph/dialogue/DSL/
  FBX/audio лимиты: поднять/конфигурируемо по таблицам выше.
- **T-300 (P2)**: material/render/light/acoustics/deform лимиты и
  GPU-путь (lights >8, cache 64→256, acoustics triangles/paths).

## 10. Статус выполнения (01.01.2027 21:30 GMT+3)

- **Готово/принято по модульным проверкам:** T-296a (rig joints 64→256;
  GPU palette 64 задокументирована), T-297a (environment/scene; дефолт
  sky 256 сохранён), T-298 (editor limits; 132 passed), T-299a
  (dialogue/DSL), T-299b (audio), T-299c (mesh/morph/FBX/native_asset),
  T-299d (animation), T-300a (material/lighting/acoustics/deform),
  T-300b (point lights 16; GLSL согласован).
- **В работе:** T-299e (execution/factory/assets/baking).
- **Осталось/запланировано:** T-300c (boxing `DrawCommand::SetLighting`
  из-за clippy `large_enum_variant`), T-296b (путь influences 4→8 —
  требует изменения SkinWeights/формата/GPU-атрибутов), T-302 JSON-cleanup
  (решение владельца), `ProjectLimits`-конфиг (T-297b), T-303b CPU
  batch/parallel — только fallback/parity. Риски: `mesh_edit`
  `MAX_STABLE_ID` (2 097 151) ниже новых лимитов граней/рёбер; FBX
  `MAX_FBX_NODE_NAME_LEN=256` при `u8`-длине имени 255 в заголовке;
  тесты некоторых модулей ждут стабилизации общего дерева для полного
  прогона.
