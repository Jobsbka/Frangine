# 3Tone — разбор легаси и идей (рабочий документ владельца)

Обновлено: 29.12.2026. Источники: `gres/ArxTech`, `gres/Werkkzeug4`,
`gres/Werkkzeug4CE`, `gres/kkrieger-werkkzeug3` (GenThree/Werkkzeug3),
`gres/3tone` C++, `3tone/src` C++, `3tone/docs`. Всё читалось только как
источник идей/требований; код не копировался.

## 1. GenThree / Werkkzeug3 / Werkkzeug4 (Farbrausch)

### Что там есть
- **Operator Stacking / граф операторов** как основа тулинга (текстуры, меши,
  материалы, FX-цепочки, анимация) и **скриптовый слой**: GenThree задумывался
  как замена operator graph на скрипт, компилируемый в компактный байткод/код;
  идея «хранить всё в сжимаемой форме» позже превратилась в dispack/kkrunchy.
- **Сильный типизированный schema-язык** (`genthree/system.txt`): классы с
  диапазонами и масштабами (`float3 scale = ... [*0.01]`, `int count = 1
  [1..256]`), `bitmap`, `mesh`, `material`, `scene`, `matpass`, `fxchain`,
  `matrix`, `spline`, `player`, `meshanim`. Идея: параметры имеют единицы
  измерения, диапазоны и квантование — это стоит учесть в будущей мета-модели
  узлов/редактора (сейчас в Rust `Node` хранит просто `BTreeMap<String, Value>`).
- **Shader-язык и компилятор** (altona `asc`, `wz4frlib/*.asc`, `shadercomp`,
  `.ops`-описания операторов, `shaderdis`, `compile_dx/cg`). Идея: единый
  декларативный язык шейдеров/операторов, из которого генерируются шейдеры и
  UI-описания. Наш `shader.rs` (GLSL 110/120 + рефлексия) — первый шаг;
  полноценный DSL/компилятор — отдельное ADR.
- **FX Chain / postprocessing** (`fxchain`, `matpass`, `chaosfx`, `wpfx`,
  screen-space эффекты) и **процедурные генераторы** (`chaosmesh`, `tADF`,
  `fr033/062/063/067`, `fxparticle`, `bspline`, `chaos_font`).
- **Packing/сжатие** (`packfile`, `packfilegen`, `kkrunchy`, `dispack`) и
  **v2m-синтезатор** в `kkrieger-werkkzeug3` — идеи для компактного формата
  ассетов и собственного трекера/синтеза в будущем; сейчас у нас `3PAK` без
  сжатия и WAV/float32 аудио.
- **Altona runtime** (base/gui/network/sound/ogg): полностью свой runtime с
  портированием через `base`; перекликается с нашим принципом «ядро без
  зависимостей, системные API — в адаптерах».

### Идеи для 3Tone (не копируя код)
1. Метаданные параметров узлов: диапазоны, единицы, шаг, группа, подсказки —
   для редактора/валидации и сериализации.
2. Отдельный shader-DSL или строгая генерация GLSL из описания материала;
   сейчас есть только шаблоны `standard_material_shader`.
3. Процедурные узлы (меш/текстура/частицы) и меш-формат с нормалями/тангентами
   для освещения (сейчас `MeshAsset::Vertex3` только position+UV).
4. `matpass`/multi-pass материалы, render-to-texture как узлы графа.
5. Сжатие/упаковка ассетов (LZ/range coder) и потоковая загрузка — позже.
6. Аудио-синтез/трекер (v2m) — низкий приоритет, после стабилизации аудио.

## 2. ArxTech / ArxCore / ArxOrxtr / ArxiVirz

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
- **ArxRender/ArxSound** частично в `gres/Frangine` (код/теги, идеи).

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
   текстовый DSL для графов (сейчас JSON + NodeFactory).
4. **AssetManager с загрузчиками и search paths**: у нас есть типы и кэш, но
   нет реестра загрузчиков/поиска путей/манифеста; полезно для `3PAK`.
5. **Context isolation/sandbox**: изоляция состояния узлов в параллельном
   исполнении; у нас executor детерминирован по слоям, но нет sandbox/лимитов
   времени выполнения kernel — идея для будущего.

## 3. Легаси 3Tone C++ (`3tone/src`)

### Инвентаризация узлов/модулей и статус в Rust
| Легаси | Идея/функциональность | Статус в Rust |
| --- | --- | --- |
| `coren/basic_nodes` | ConstantInt/Float, Add, LoadTexture, PerlinNoise (рандом), FloatConsumer, SlowNode | Constant/Add/Gain/Vector3/Quaternion есть; `LoadTexture` покрыт `AssetNode`; `NoiseTexture` (свой fBm) есть; `FloatConsumer`/`SlowNode` не нужны как узлы (тестовые) |
| `coren/checker_texture`, `text_texture`, `convert_node`, `asset_node` | Checker, текст в текстуру, конвертеры типов, AssetNode | `CheckerTexture`, `TextTexture`, `Convert`/TypeRegistry, `AssetNode` (native/image/obj) — done |
| `rendern/render_nodes` | LoadMesh, Material (шейдер с нормалью/светом), Scene, Camera, RenderScene, RenderToTexture | Контракты `render.rs` (Camera, RenderScene, CommandBuffer, Renderer) есть; узлы графа render/material/camera/scene/render-to-texture **не перенесены** — нужен дизайн Value для сцен/материалов/камер (или отдельный граф рендера) |
| `soundn/generator_nodes` | SineOscillator, WhiteNoise | `audio_nodes.rs` — done |
| `soundn/filter_nodes`, `mixer_nodes` | BiquadFilter, Gain, Mixer (N входов), Panner | Процессоры done; `AudioPreset` Mixer done; **bridge mixer** — T-028; legacy Mixer с несколькими входами/гейнами |
| `soundn/io_nodes` | AudioOutputNode (callback устройства), AudioFileWriterNode, AudioFileReaderNode (WAV playhead/loop) | `AudioClipSource` (reader), `AudioGraph::render_to_wav`, платформенный audio output есть; **AudioOutputNode как узел графа** и writer-узел не сделаны; offline render покрыт |
| `soundn/spatial_nodes` + `sound/ga_spatial` | GASpatializer (PGA/motor), speed of sound, Doppler, distance/rear attenuation, stereo gains | `spatial.rs` — distance/rear/panning done; **PGA/Doppler/speed-of-sound не перенесены** |
| `core/math/ga` + `mathn/ga_nodes` | Geometric Algebra (PGA3D, multivectors, versors, SIMD) и GA-узлы | **Центральный матаппарат по ADR-011**; пока в Rust только Vector3/Quaternion; GA-слой реализуется в T-040..T-046, затем мигрируют все подсистемы |
| `ui/input_manager` + `nodes/uin` | InputManager (keys/mouse), UI-узлы Canvas/Rect/Text/Image/Button/Checkbox/Slider/…, UIRenderNode | `input.rs`/`input snapshots` есть, `ui.rs` Button/Slider/layout/TextLayout/атлас есть; **полноценный UI-граф и UI-рендер (draw list → backend) не сделаны** |
| `game/*` | Game/GameLoop, Scene, GameObject, DoodleJump | `game.rs` (Scene/GameLoop/сериализация), `examples.rs` DoodleJump headless — done; 2D-рендер объектов в нативе пока через `SceneApp`-демо |
| `render/*` | GraphicsDevice (шейдеры/меши/материалы/текстуры/FBO), CommandBuffer, Camera, Font (stb), RenderTarget | Контракты/команды/FBO/камера есть; GL-путь: GLSL 120 shader path с fallback (T-024, проверка нативным гейтом); Font — собственный TTF-парсер/растеризация/атлас; **нет нормалей/освещения, нескольких проходов, UI-рендера** |
| `assets/asset_manager` | PNG через stb, сырые бинарные текстуры/меши, кэш | Собственный PNG/BMP/TGA, версионированные текстуры/меши v2, OBJ, кэш, `3PAK`; **нет поиска путей/загрузчиков/манифеста** |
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
  кнопок/слайдеров (в Rust примитивы уже есть, но нет UI-модели/графа/рендера).
- `ga_spatial` поддерживал скорость звука и Doppler — полезная фича для 3D
  аудио; в `spatial.rs` её нет (кандидат в бэклог).
- Легаси `LoadMeshNode` читал сырой `.3tm` без версии; наш формат версионирован
  (`3MSH` v2) — не повторять ошибку.
- Легаси `TextTextureNode` при ошибке шрифта возвращал заглушку 64x64 — в Rust
  мы возвращаем ошибку (правильно), не маскировать.
- Легаси `MaterialNode` использовал GLSL 450 (`layout(location=...)`,
  `transpose(inverse(uModel))`, нормаль/свет), а наш GL-путь — GLSL 120
  compatibility; при переносе освещения (T-032) нужен осознанный выбор
  версии/профиля и нормальной матрицы.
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
- [ ] T-030 UI draw list / UI graph nodes (Canvas/Rect/Text/Image/Button +
      backend draw) — высокий продуктовый смысл для игр/тулинга.
- [ ] T-031 Render graph nodes: Material/Camera/Scene/RenderToTexture kernels;
      расширить Value (Scene/Material/Camera) или отдельный render graph.
- [ ] T-032 Mesh v3: нормали/тангенты + освещение (legacy Material shader),
      multi-pass/`matpass`.
- [ ] T-033 Spatial audio: Doppler + speed of sound + PGA опционально.
- [ ] T-034 Asset pipeline: search paths, loader registry, manifest, загрузка
      `3PAK` в AssetManager.
- [ ] T-035 Execution backends: fixed-step/frame-barrier/adaptive scheduler
      (не ломая DAG), sandbox/timeouts, performance budgets.
- [ ] T-036 DSL/скриптовый слой графов (идеи ArxCore/GenThree), ADR.
- [ ] T-037 Собственный shader DSL/компилятор в духе `.asc`/алгоритмов
      shadercomp; сейчас есть только валидация/рефлексия GLSL.
- [ ] T-038 Плагины/extension API (ArxCore plugin/extension_api).
- [ ] T-039 Сжатие/упаковка ассетов (идеи packfile/kkrunchy).
