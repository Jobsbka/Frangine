# 3Tone — разбор легаси и идей (рабочий документ владельца)

Обновлено: 30.12.2026. Источники: `gres/ArxTech`, `gres/Werkkzeug4`,
`gres/Werkkzeug4CE`, `gres/kkrieger-werkkzeug3` (GenThree/Werkkzeug3),
`gres/Frangine` (ArxRender/arxsound и старый C++ 3tone), `gres/WZ4DS`,
`gres/WZ4QR`, `gres/3tone` C++, `3tone/src` C++, `3tone/docs` (включая
`diary/`). Всё читалось только как источник идей/требований; код не
копировался.

## 1. GenThree / Werkkzeug3 / Werkkzeug4 (Farbrausch)

### Что там есть
- **Operator Stacking / граф операторов** как основа тулинга (текстуры, меши,
  материалы, FX-цепочки, анимация) и **скриптовый слой**: GenThree задумывался
  как замена operator graph на скрипт, компилируемый в компактный байткод/код;
  идея «хранить всё в сжимаемой форме» позже превратилась в dispack/kkrunchy.
- **CSL (Chaos' Scripting Language)** в `genthree/OVERVIEW.txt` + `system.txt`:
  стековая машина с тремя стеками — I-стек (16.16 fixed point, без float),
  R-стек (вызовы/циклы), O-стек (типизированные объекты: bitmap, mesh,
  material, ...). У операторов есть **декларативные сигнатуры**: диапазоны и
  маски параметров (`int id = 1 [ 1 .. 255 ]`, `int mask = 0 [ "mask8:f" ]`),
  stack-effect `( mesh material -- mesh )`, числовой binding-ID (положительные —
  скриптовые функции, отрицательные — нативные), теги поведения (`mod` =
  in-place модификация) и **горячая клавиша** (`'m'`). Часть операторов
  (Crashzoom/FXWideBlur) написана на самом CSL поверх `Blend4x`; GUI
  генерирует из op-stacking регулярный CSL-код (OnGenerate/OnFrame/timeline).
  Это готовый прообраз **метаданных узлов + DSL + автогенерации UI/горячих
  клавиш**; код/байткод не копировать (лицензия Farbrausch, только идеи).
- **Сильный типизированный schema-язык** (`genthree/system.txt`): классы с
  диапазонами и масштабами (`float3 scale = ... [*0.01]`, `int count = 1
  [1..256]`), `bitmap`, `mesh`, `material`, `scene`, `matpass`, `fxchain`,
  `matrix`, `spline`, `player`, `meshanim`. Идея: параметры имеют единицы
  измерения, диапазоны и квантование — это стоит учесть в будущей мета-модели
  узлов/редактора (сейчас в Rust `Node` хранит просто `BTreeMap<String, Value>`).
- **Shader-язык и компилятор** (altona `asc`, `wz4frlib/*.asc`, `shadercomp`,
  `.ops`-описания операторов, `shaderdis`, `compile_dx/cg`). В `Werkkzeug4/wz4`
  операторы разделены на пары `*_ops.ops` (описание/параметры) и `*.asc`
  (шейдер), плюс отдельные C++ реализации: `chaosmesh`, `adf` (distance fields),
  `tron`, `fr063_mandelbulb`/`sph`/`tron`, `fxparticle`/`fxparticle_mc`
  (monte-carlo частицы), `screens4fx`, `kbfx`, `chaosfx`, `bspline`,
  `chaos_font`, `pdf`, `packfile`/`packfilegen`, `genvector`. Идея: единый
  декларативный слой `.ops`/`.asc` для процедурных узлов и материалов;
  наш `shader.rs` (GLSL 110/120 + рефлексия) — первый шаг, полноценный DSL —
  отдельный ADR. Не переносить чужие алгоритмы без лицензионной проверки.
- **FX Chain / postprocessing** (`fxchain`, `matpass`, `chaosfx`, `wpfx`,
  screen-space эффекты) и **процедурные генераторы** (см. выше).
- **Packing/сжатие** (`packfile`, `packfilegen`, `kkrunchy`, `dispack`) и
  **v2m-синтезатор** в `kkrieger-werkkzeug3` — идеи для компактного формата
  ассетов и собственного трекера/синтеза в будущем; сейчас у нас `3PAK` без
  сжатия и WAV/float32 аудио.
- **Altona runtime** (base/gui/network/sound/ogg): полностью свой runtime с
  портированием через `base`; перекликается с нашим принципом «ядро без
  зависимостей, системные API — в адаптерах». В `WZ4QR`/`WZ4DS` — лишь
  портативные заготовки (Core/types, 2D-вектор и т.п.), самостоятельной
  ценности для Rust-ядра почти не несут; `werkkzeug4CE/data/Tutorial.wz4` —
  пример старого формата проекта (только для идеи формата/чтения, не копировать).

### Идеи для 3Tone (не копируя код)
1. Метаданные параметров узлов: диапазоны, единицы, шаг, группа, enum-маски,
   подсказки, горячие клавиши, признак in-place/`pure`/`volatile` — для
   редактора/валидации и сериализации (сейчас `Node` — просто map).
2. Отдельный shader-DSL или строгая генерация GLSL из описания материала/
   процедурного узла (`.ops`+`.asc` как концепция); сейчас есть только
   шаблоны `standard_material_shader`/lit.
3. Процедурные узлы (меш/текстура/частицы/ADF/Mandelbulb/BSpline/FX) и
   меш-формат с нормалями/тангентами для освещения: нормали уже есть (T-032),
   тангентов/касательных и процедурных мешей пока нет.
4. `matpass`/multi-pass материалы, render-to-texture как узлы графа.
5. Сжатие/упаковка ассетов (LZ/range coder) и потоковая загрузка — позже
   (сейчас `3PAK` без сжатия).
6. Аудио-синтез/трекер (v2m) — низкий приоритет, после стабилизации аудио.

## 2. ArxTech / ArxCore / ArxOrxtr / ArxiVirz / ArxRender / ArxSound

### Что там есть
- **ArxCore**: граф, узлы, типы, контекст, executor, backend-абстракция с
  реализациями `cyclic_graph_backend`, `fixed_step_backend`,
  `frame_barrier_backend`, `realtime_backend`, `thread_pool_backend`;
  `dsl` (текстовый DSL-парсер/билдер?), `plugin`/`extension_api`, `protocol`,
  `serialization` (текстовый AC), `validation`, `baker`, `AssetManager` с
  подключаемыми загрузчиками и search paths.
- **ArxOrxtr**: оркестратор — `registry`, `scheduler`, `meta_node`,
  `orchestrator`, `context` с изоляцией, политики `adaptive_policy`,
  `async_policy`, `frame_sync_policy`, `error_handler`, `sandbox`,
  `performance_monitor`, `graph_definition`, `execution_result`, `asset`.
- **ArxiVirz**: полиморфные узлы (`polymorphic_node`).
- **ArxRender/ArxSound** (в `gres/Frangine`): C++-контракты с
  callback-таблицей backend'а (`AR_backend_callbacks`: context/device/surface/
  buffer/texture/shader/pipeline/command buffer, register backend,
  priority-list выбора backend'а, `AR_context_config` с логом/аллокаторами/
  debug_layer), отдельные `surface`, `device`, `resource`, `pipeline`,
  `command`, `log`; backend'ы null/OpenGL/GLES/Vulkan/Metal/WebGL (крупные
  заготовки, зрелость не проверялась; null — для CI/headless). В `arxsound`:
  `AS_result` (коды ошибок: invalid args/operation, no backend/device/API,
  OOM, not implemented, busy, at end, format/channels/sample-rate not
  supported), типы устройств `playback/capture/duplex/loopback`, состояния
  устройства (uninitialized/stopped/starting/started/stopping), share mode,
  performance profile, channel maps (WAV/ALSA/Pulse/CoreAudio/WEBCOMP),
  runtime linking (`dlopen/dlsym`), backend'ы null/WASAPI/ALSA/AAudio/
  CoreAudio/DirectSound/WinMM/WebAudio.
- **ArxTech/ArxRender** и `ArxTech/ArxSound` — в основном структура
  контрактов; в `gres/Frangine` — более полные заготовки.

### Идеи для 3Tone
1. **Backend-режимы исполнения графа**: фиксированный шаг, барьер кадра,
   realtime-приоритеты, циклические графы (с явным контрактом состояния).
   Сейчас core Graph — строгий DAG с отказом от циклов; это осознанное
   решение, но для игрового цикла/фидбэка может понадобиться отдельный
   stateful-режим (ADR и отдельное ТЗ, не ломая DAG-инварианты).
2. **Оркестратор/планировщик политик** (adaptive/async/frame-sync) и
   performance monitor — развить наш профилировщик до планировщика задач с
   бюджетами кадра; начинать с простого (после стабилизации рендера).
3. **Плагины/расширения и DSL**: продумать безопасный реестр расширений и
   текстовый DSL для графов (сейчас JSON + NodeFactory); идея CSL-подобных
   сигнатур `(inputs -- outputs)` с диапазонами/масками параметров и
   binding-ID — для DSL/редактора/автогенерации UI.
4. **AssetManager с загрузчиками и search paths**: уже есть типы, кэш, поиск
   путей/автозагрузка; нет манифеста/реестра загрузчиков и загрузки `3PAK`
   в AssetManager — кандидат в бэклог.
5. **Context isolation/sandbox**: изоляция состояния узлов в параллельном
   исполнении; у нас executor детерминирован по слоям, но нет sandbox/лимитов
   времени выполнения kernel — идея для будущего.
6. **Backend capabilities/selection + диагностика**: наш рендер-контракт
   (`Renderer`/`CommandBuffer`/headless/GL) можно дополнить явным выбором
   backend'а/приоритетами, capability-флагами, null-backend для CI и
   структурированным логом; для аудио — device enumeration/capture-режимы и
   расширенная таксономия ошибок. Не тащить C++-слой как есть — только
   контрактные идеи.

## 3. Легаси 3Tone C++ (`3tone/src`)

### Инвентаризация узлов/модулей и статус в Rust
| Легаси | Идея/функциональность | Статус в Rust |
| --- | --- | --- |
| `coren/basic_nodes` | ConstantInt/Float, Add, LoadTexture, PerlinNoise (рандом), FloatConsumer, SlowNode | Constant/Add/Gain/Vector3/Quaternion есть; `LoadTexture` покрыт `AssetNode`; `NoiseTexture` (свой fBm) есть; `FloatConsumer`/`SlowNode` не нужны как узлы (тестовые) |
| `coren/checker_texture`, `text_texture`, `convert_node`, `asset_node` | Checker, текст в текстуру, конвертеры типов, AssetNode | `CheckerTexture`, `TextTexture`, `Convert`/TypeRegistry, `AssetNode` (native/image/obj) — done |
| `rendern/render_nodes` | LoadMesh, Material (шейдер с нормалью/светом), Scene, Camera, RenderScene, RenderToTexture | Контракты `render.rs` (Camera/GA, RenderScene, CommandBuffer, Renderer, render targets) есть; lit-шейдеры/нормали/GA-трансформации мешей есть; **render-узлы графа (Material/Scene/Camera/RenderScene/RenderToTexture как Value/kernels) не перенесены** — нужен дизайн Value или отдельный граф рендера |
| `soundn/generator_nodes` | SineOscillator, WhiteNoise | `audio_nodes.rs` — done |
| `soundn/filter_nodes`, `mixer_nodes` | BiquadFilter, Gain, Mixer (N входов), Panner | Процессоры done; `AudioPreset` Mixer/bridge mixer done; legacy Mixer с несколькими входами/гейнами |
| `soundn/io_nodes` | AudioOutputNode (callback устройства), AudioFileWriterNode, AudioFileReaderNode (WAV playhead/loop) | `AudioClipSource` (reader), `AudioGraph::render_to_wav`, платформенный audio output есть; **AudioOutputNode как узел графа и writer-узел не сделаны**; offline render покрыт |
| `soundn/spatial_nodes` + `sound/ga_spatial` | GASpatializer (PGA/motor), speed of sound, Doppler, distance/rear attenuation, stereo gains | `spatial.rs` на GA-моторах (позиция/ориентация/дистанция/rear/panning/`process_mono_to_stereo`) — done (T-045); **Doppler и speed-of-sound в Rust пока нет** (в легаси `setDopplerEnabled`/`setSpeedOfSound`, по умолчанию 343 м/с) |
| `core/math/ga` + `mathn/ga_nodes` | Geometric Algebra (PGA3D, multivectors, versors, SIMD) и GA-узлы | **Центральный матаппарат по ADR-011/013**: `ga.rs` (PGA3D, `Motor`, сигнатуры, конверсии), GA-узлы/`Value::Pga3d`/`Motor`, камера/меш/Renderable/spatial, `ga_acoustics`, `ga_lighting` — done (T-040..T-044c/T-048/T-049); впереди GA-поля/DSL/редактор |
| `ui/input_manager` + `nodes/uin` | InputManager (keys/mouse), UI-узлы Canvas/Rect/Text/Image/Button/Checkbox/Slider/…, UIRenderNode | `input.rs`/input snapshots, `ui.rs` Button/Slider/layout/kerning/TextLayout/атлас; `ui_core` (UI-050, Arena) в работе; **editor immediate/dock, retained HUD, node editor и UI-рендер (draw list → backend) — в бэклоге UI-051..057** |
| `game/*` | Game/GameLoop, Scene, GameObject, DoodleJump | `game.rs` (Scene/GameLoop/сериализация), `examples.rs` DoodleJump headless — done; 2D-рендер объектов в нативе пока через `SceneApp`-демо |
| `render/*` | GraphicsDevice (шейдеры/меши/материалы/текстуры/FBO), CommandBuffer, Camera, Font (stb), RenderTarget | Контракты/команды/FBO/камера есть; GL-путь: GLSL 120 shader path + lit path с fallback (T-024/T-032, проверка нативным гейтом); Font — собственный TTF-парсер/растеризация/атлас/кернинг; **нет multi-pass/UI-рендера/tangents** |
| `assets/asset_manager` | PNG через stb, сырые бинарные текстуры/меши, кэш | Собственный PNG/BMP/TGA, версионированные текстуры/меши v3, OBJ vn, кэш, `3PAK`, поиск путей/автозагрузка/кэш; **нет загрузки `3PAK` в AssetManager/манифеста** |
| `sound/miniaudio_backend` | miniaudio (сторонняя) | Заменено собственными WASAPI/ALSA адаптерами; realtime-инварианты сохранены |

### Замеченные идеи/нюансы легаси
- В легаси UI-узлы обменивались через `Context::state` строковыми ключами
  (`ui.text.xxx`, `ui.mode`), а `UIRenderNode` исполнял GL-команды прямо в
  `execute`, кэшируя quad-mesh/шейдер в статических переменных
  (`createQuadMesh`/`createUIMaterial`), сортировал `ui.drawCommands` по
  `zOrder`, сам ставил viewport/blend/depth state. В Rust так делать нельзя:
  узлы/модель должны быть чистыми и портируемыми, а рендер — отдельным
  адаптером (`UiDrawList` → команды backend'а).
- Легаси `SceneNode`/`RenderSceneNode`/`RenderToTextureNode` также вызывают
  `GraphicsDevice`/GLFW прямо из `execute` (и получают aspect из окна);
  `SceneNode` фактически не сериализует renderables (заглушка). В Rust
  render-узлы должны возвращать данные/описания, которые хост конвертирует в
  `CommandBuffer`; для `RenderToTexture` нужен явный контракт ресурсов.
- Легаси UI: `RectNode`/`TextNode`/`ImageNode`/`ButtonNode`/`SliderNode`/
  `HorizontalLayoutNode`/`VerticalLayoutNode`/`CanvasNode`, цвета/размеры/
  позиции/zOrder/visibleMode, layout-контейнеры с `m_children` (но дети не
  подключены к графу executor'ом — фактически вложенные данные). Полезные
  идеи: zOrder-сортировка, visibleMode-фильтр, layout-контейнеры, состояния
  кнопок/слайдеров (в Rust примитивы уже есть, но нет UI-модели/графа/рендера;
  новые UI-системы делаются по ADR-012, а не копированием этой схемы).
- `ga_spatial` поддерживал скорость звука и Doppler — полезная фича для 3D
  аудио; в `spatial.rs` её пока нет (кандидат в бэклог). Ориентация слушателя
  задаётся `forward/up` с ортонормированием, поза — мотором; в Rust это уже
  есть на GA-моторах.
- `ga/math`: легаси-`point()` хранил точку в grade-1 (неверно для PGA3D),
  `wedge()` некорректно считал знак (`popcount(a & b)` вместо числа
  перестановок), `Versor::slerp` брал exp/log от полного мотора (смешивает
  перенос и вращение). В Rust это осознанно не портировано: каноническая
  точка grade-3, корректный знак клина, decoupled rotor-slerp + линейный
  перенос (ADR-011). Полезные идеи легаси: обобщённая сигнатура
  `Signature<P,Q,R>` (PGA3D/CGA3D/GA11/GA10), `dual`/`involute`/`conjugate`,
  `motor_from_matrix`/`motor_to_matrix`, `VersorTransformNode`,
  `ConstantMultivector`/`GeometricProduct`/`Wedge` узлы — соответствуют нашим
  `ga.rs`, конверсиям-границе и GA-узлам/`Value`.
- Легаси `LoadMeshNode` читал сырой `.3tm` без версии; наш формат версионирован
  (`3MSH` v3) — не повторять ошибку.
- Легаси `TextTextureNode` при ошибке шрифта возвращал заглушку 64x64 — в Rust
  мы возвращаем ошибку (правильно), не маскировать.
- Легаси `MaterialNode` использовал GLSL 450 (`layout(location=...)`,
  `transpose(inverse(uModel))`, нормаль/свет), а наш GL-путь — GLSL 120
  compatibility; при переносе освещения (T-032) сделан осознанный выбор
  версии/профиля и нормальной матрицы (плюс fallback).
- Многие легаси-файлы имеют cp1251/битую кодировку комментариев; полезные
  заметки — `3tone/docs/diary/*`, `gres/kkrieger-werkkzeug3/genthree/OVERVIEW.txt`,
  `system.txt`, `concept.txt`, `gres/Werkkzeug4CE/altona/altona.doc.txt`.
- В `gres/` есть сторонние проекты (nlohmann/json, glfw, yasm, stb, CEF,
  PhysX-упоминания) и смешанные лицензии (BSD/MIT/zlib и т.п.) — код/ассеты
  не копировать, только идеи; фиксировать в `THIRD_PARTY.md` при переносе
  форматов.

## 4. Что проверить руками при возможности (owner testing)
- `cargo run -- import-texture` на реальных PNG из `gres/.../json-src/docs`
  (проверено 29.12: 8-bit/dynamic и 4-bit palette работают).
- `cargo run -- import-texture` на BMP/TGA, `import-mesh` на реальных OBJ,
  `pack`/`inspect-pack`/`unpack`, `render-audio` на пресетах.
- `textexture`/`chess` узлы через `run-graph` с JSON графом.
- Нативные smoke/render-check на Windows и Linux/Xvfb (полные гейты ~02:40).

## 5. Кандидаты в бэклог из легаси (приоритизировать по факту времени)
- [x] T-032 Mesh v3: нормали + освещение (lit-шейдеры + GL lit path) — done.
- [x] T-033/T-045 Spatial audio: GA-моторы/дистанция/панорама — done;
      Doppler + speed of sound — отдельный кандидат.
- [x] T-034 Asset pipeline: search paths/auto-load/cache — done; загрузка
      `3PAK` в AssetManager/манифест — кандидат.
- [ ] Render graph nodes: Material/Camera/Scene/RenderToTexture kernels
      (Value или отдельный граф, конверт в CommandBuffer) — высокий смысл.
- [ ] UI: `ui_core` (UI-050), затем ui_immediate/dock/HUD/node_editor/render
      (UI-051..057, ADR-012) — высокий продуктовый смысл.
- [ ] Node metadata: диапазоны/единицы/маски/группы/горячие клавиши/
      in-place/pure/volatile + валидация и автогенерация UI (идея CSL).
- [ ] Execution backends: fixed-step/frame-barrier/adaptive scheduler
      (не ломая DAG), sandbox/timeouts, performance budgets.
- [ ] DSL/скриптовый слой графов (идеи ArxCore/GenThree CSL), ADR.
- [ ] Собственный shader DSL/компилятор в духе `.asc`/`.ops`/shadercomp;
      сейчас есть только валидация/рефлексия GLSL и шаблоны lit/standard.
- [ ] Плагины/extension API (ArxCore plugin/extension_api).
- [ ] Сжатие/упаковка ассетов (идеи packfile/kkrunchy) — позже.
- [ ] Процедурные узлы из Werkkzeug4 (ADF/chaosmesh/частицы/bspline/
      mandelbulb/screens4fx) — по одному, с лицензионной чистотой кода.
- [ ] Render/audio backend контракты: capabilities/выбор/лог, null-backend
      для CI, audio capture/device enumeration/расширенные коды ошибок.

## 6. Свежие находки 30.12.2026 (конкретика для следующих ТЗ)
1. **CSL-метаданные операторов** (`genthree/OVERVIEW.txt`): параметры с
   диапазонами и enum-масками, stack-effect, binding-ID, теги `mod` и hotkey —
   прямой прообраз метаданных узлов и DSL для 3Tone; особенно полезно для
   редактора/нод-графа и автогенерации UI-контролов.
2. **Werkkzeug4 `.ops`+`.asc`**: описание оператора и шейдер разделены, из
   этого генерируется runtime/GUI; наш `shader.rs` можно развивать в сторону
   описания материала/узла, из которого генерятся варианты GLSL.
3. **ArxRender/ArxSound backend-контракты** (`gres/Frangine`): callback-таблица,
   выбор backend'а по приоритету, null-backend, коды ошибок, типы устройств
   (capture/duplex/loopback), состояния и профили производительности — идеи
   для будущих capability/диагностики рендера и аудио (не копировать C++).
4. **GA-легаси vs Rust**: наши `ga.rs`/`ga_acoustics.rs`/`ga_lighting.rs` уже
   строже легаси (каноническая точка, знак клина, decoupled slerp, проверки
   NaN/лимитов); недостающие идеи — Doppler/speed-of-sound (закрыто T-042) и
   GA-поля/узлы полей (T-047a/T-051a), а не векторные обёртки.
5. **`render/material.cpp` (30.12.2026)**: легаси `Material` — это
   `shader` + именованные текстуры (`std::unordered_map<std::string,
   Texture>`) + именованные параметры-униформы (`std::unordered_map<string,
   std::any>`: int/f32/bool/vec3/vec4/mat4), которые `apply()` биндит через
   рефлексию/имена шейдера. Наш `render::Material` пока только
   `albedo+texture` (плюс lit-шейдер с фиксированным светом). Полезная идея
   на будущее: **именованные параметры/текстуры материала + рефлексия
   `shader.rs`** (сейчас рефлексия уже есть) для произвольных шейдеров/
   материалов и `matpass`; не копировать реализацию, спроектировать
   типизированно (enum значений, лимиты, без `std::any`, сериализация).
   Кандидат T-058.
6. **`nodes/soundn/spatial_nodes.cpp` (30.12.2026)**: легаси
   `GASpatializerNode::process` **аллоцирует `AudioBuffer monoInput` в
   real-time колбэке** (и вызывает `clear()`), плюс `listenerForward`/
   `listenerUp` по отдельности перезаписывают ориентацию друг друга
   (несогласованный фрейм). Это антипример: наш `SpatialProcessor`/`Spatializer`
   заранее готовит буферы, не аллоцирует в `process`, а ориентация задаётся
   через `set_orientation(forward, up)` с ортонормированием; GA-позы +
   `doppler_factor()` (T-042) — чистый query, без ресинтеза в колбэке.
7. **DEMO-002 и UI-стек (30.12.2026)**: собственный UI-стек (`ui_core`,
   `ui_immediate`, `ui_text`, `ui_render`, `ui_immediate`, `ui_hud`,
   `ui_hud_anim`, `ui_dock`, `ui_node_editor`, `ui_ga`, `Renderer::submit_ui`)
   закрывает базовые потребности редактора/HUD/меню; осталось UI-053b
   (отрисовка dock/drag), интеграция `ui_ga` в `ui_core` (T-053b), звук в
   DEMO-002 (опционально).
8. **Скелетная анимация/риг в легаси (30.12.2026)**: в `gres/3tone/src` и
   `3tone/src` (C++/Python) собственной skeletal animation/skinning подсистемы
   **нет** (найдены только упоминания `spline`/`player`/`meshanim` в схеме
   GenThree/Werkkzeug4 — идеи параметрической анимации, не риг). Реализация
   скелета/скиннинга/клипов/IK в Rust — новая подсистема, не порт; проект —
   `docs/ANIMATION_RESEARCH.md` + `docs/ADR/ADR-014-animation-rig-pga.md`
   (PGA3D-моторы, CPU LBS+DQS эталон, GPU палитры, FBX semantic extraction).
   Реальный `cat.fbx` (assets пользователя) — статический меш без рига;
   скелетные данные — только на новых фикстурах (T-062c..e).
