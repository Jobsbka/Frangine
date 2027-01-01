# 3Tone — архитектура движка

Статус: рабочая версия владельца продукта (обновлено 01.01.2027 21:30 GMT+3).
Основано на изучении Rust-крейта `3tone/` и легаси-референсов в `gres/`
(`ArxTech`, `Werkkzeug4`/`werkkzeug4CE`, `kkrieger-werkkzeug3`, `3tone` C++).

## 1. Видение

3Tone — проприетарный кроссплатформенный движок для игр и мультимедиа.
Пользователь собирает сцены, ассеты, аудио и логику как **типизированный граф
узлов**, запекает тяжёлые подграфы в ассеты и запускает их в реальном времени на
целевых платформах. Движок полностью самописный: ядро не имеет сторонних
crate-зависимостей, системные API подключаются тонкими `#[cfg]`-адаптерами.

Три опоры продукта:

1. **Граф как единый язык описания** — вычисления, процедурные текстуры/меши,
   аудио-цепочки, рендер-граф, UI и игровая логика.
2. **Bake-and-play** — редактор/офлайн-пайплайн запекает подграфы в
   детерминированные ассеты, рантайм воспроизводит их с real-time гарантиями.
3. **Портируемость** — платформенный слой изолирован, ядро и контракты
   одинаковы на Windows/Linux/macOS/консолях/мобильных. Игра/движок обязаны
   компилироваться кроссплатформенно (ПК / Mobile / Console); конкретные
   адаптеры подключаются через `#[cfg]`/`platform_*.rs`, а игровой и
   инструментальный код не должен зависеть от Win32 напрямую. Приоритет
   текущей разработки — Windows UI/инструментарий; Linux-тесты через WSL —
   позже (см. `docs/ENVIRONMENT.md`).

**Русский язык — основной (30.12.2026).** Интерфейс и всё пользовательское
наполнение (редактор, демо, HUD, диалоги, консоль, CLI, ошибки) полностью
русифицированы по умолчанию; английская локаль может быть второй/переключаемой.
Нативная кириллица обязательна везде: TTF-шейпинг/кернинг, bitmap-fallback с
кириллицей, ввод, UTF-8 пути/имена/логи, тесты с кириллицей и кириллическими
путями (`docs/LOCALIZATION.md`).

**Не MVP.** 3Tone — не MVP-прототип: по `gres/3tone/docs/Constant.txt` и
решению владельца продукта каждый инкремент делается production-grade
(контракты, типизированные ошибки, лимиты, детерминизм, real-time safety,
тесты). Лимиты вроде 64 суставов/4 влияний/uniform-палитры — начальные
границы с планом расширения (UBO/texture-палитра, JOINTS_1/WEIGHTS_1,
дополнительные графические бэкенды), а не потолок продукта. Опорная машина:
`docs/ENVIRONMENT.md` (Windows 11 Home Build 26100, i5-12490F, 16 GiB,
RTX 3060 12 GiB, Rust 1.95.0 + MSRV 1.70.0, VS 2022 17.14.5; WSL 3.0.5.0
Ubuntu 2 доступен для будущих Linux-тестов).

## 2. Слои и модули Rust-крейта (`3tone/rust/src`)

```
L6 Tooling/CLI     main.rs, examples.rs, profile.rs
L5 Game/UI/Input   game.rs, ui.rs, ui_core.rs, ui_immediate.rs, ui_text.rs,
                   ui_ga.rs, ui_render.rs, ui_dock.rs, ui_hud.rs,
                   ui_hud_anim.rs, ui_node_editor.rs, arena_demo.rs,
                   input.rs, resource.rs; examples/arena_demo.rs (DEMO-002)
L4 Render          render.rs, shader.rs, platform_gl.rs (общий GL-рендерер)
L3 Audio           audio.rs, audio_nodes.rs, audio_graph.rs, audio_asset.rs,
                   audio_bridge.rs, spatial.rs, dsp.rs
L2 Assets/Graph    lib.rs (Graph), runtime.rs (Executor/Value), nodes.rs,
                   factory.rs, types.rs, baking.rs, assets.rs, image.rs,
                   font.rs, pack.rs, json.rs, math.rs, ga.rs, ga_acoustics.rs,
                   ga_lighting.rs
L1 Platform        platform.rs (контракты: Window/GraphicsContext/AudioOutput),
                   platform_win32.rs, platform_wasapi.rs, platform_x11.rs,
                   platform_alsa.rs, platform_gl.rs, headless.rs, native.rs
L0 Core            std только; типы ошибок, контракты, детерминизм
```

Дополнения 31.12.2026 (движок/редактор/системы; DEMO-004 снято):
`plugin.rs` (реестр расширений/манифесты), `dsl.rs` (скриптовый слой графов),
`shader_dsl.rs` (GLSL DSL/компилятор 120/330), `lod.rs` (QEM LOD),
`morph.rs` (morph targets CPU+GPU), `ga_ik.rs`/`ga_operators.rs` (IK/GA-граф),
`cga.rs`/`cga_deform.rs` (CGA3D линии/зоны/триггеры/коллайдеры/деформации),
`ga_scene.rs`/`ga_animation.rs`/`ga_lighting.rs`/`ga_acoustics.rs`,
`collision3d.rs`, `character_controller.rs`, `iso_world.rs`, `dialogue.rs`,
`net.rs`/`net_sim.rs`/`platform_net.rs` (NET-001..004), `skinning.rs`/`skeleton.rs`/
`animation.rs`/`animation_controller.rs` (скиннинг/morph/NLA/retarget),
`environment_kit.rs` (ENV-001 artbook kit, только как движковый инструмент),
`examples/editor/rigging.rs` (редактор). План и DoD —
`docs/ENGINE_PRODUCTION_ROADMAP.md`; бэклог — `docs/tasks/T-111-parallel-engine-batch.md`.

Ключевые контракты новых модулей (31.12):
- `plugin.rs`: `PluginManifest` (имя/версия/зависимости/точки расширения,
  strict JSON schema v1), `PluginRegistry` (детерминированный порядок
  загрузки, циклы/дубли/версии → typed `PluginError`), безопасные handlers
  без динамической загрузки кода.
- `dsl.rs`: лексер/парсер команд `create/connect/set/run/output` поверх
  `NodeFactory`/`Executor`, лимиты токенов/команд/глубины, `DslError` с
  позициями и русскими подсказками.
- `shader_dsl.rs`: AST/парсер GLSL-подобного DSL, генерация валидного GLSL
  120/330, `ShaderDslError` с `Span`, лимиты исходника/токенов/вложенности.
- `lod.rs`: QEM-симплификация `MeshAsset` с `LodError`/`LodChain`/метриками;
  `morph.rs`: `MorphAsset` (dense/sparse), веса в `MorphInstance`, morph до
  skinning (CPU reference + GPU upload path/fallback), strict JSON v1.
- `ga_ik.rs`: swing-twist, aim/two-bone/spring/override поверх `Motor`;
  `ga_operators.rs`: GA-операторы графа (GeometricProduct/Wedge/LeftContraction/
  Sandwich/Meet/Join, `MotorOperator` над `GaField`), JSON v1/executor-тесты.
- `ga_scene.rs`: детерминированный spatial index (`SceneIndex`) и indexed
  ray/nearest запросы с эквивалентностью brute-force; `cga.rs`: линии/знаки/
  зоны слышимости/триггеры/коллайдеры/детерминированные бенчмарки.
- `net.rs`/`net_sim.rs`: host-authoritative репликация мира/механизмов/событий/
  coop-действий, resync/desync, лобби/роли, детерминированный симулятор сети.
- `animation.rs`/`animation_controller.rs`: NLA/слои/sync/события/root motion/
  retarget/compression; `dialogue.rs`: циклы легальны, недостижимость —
  диагностика `unreachable_nodes()`/opt-in `validate_reachability()`.
- `editor/rigging.rs`: headless-скелет/веса/превью скиннинга для UI редактора.

### 2.1 Ядро графа (`lib.rs`, `runtime.rs`, `types.rs`, `factory.rs`, `nodes.rs`)

- `Graph`: стабильные `NodeId`, узлы с объявленными типами входов/выходов и
  параметрами; атомарные мутации (откат при ошибке), отказ от циклов, проверка
  типов портов, один источник на вход, детерминированный топологический порядок.
- `Value`: `bool`, `integer`, `number`, `vec2/3`, `quaternion`, `matrix4`, `text`,
  `bytes`, `Texture(Arc<...>)`, `Mesh(Arc<...>)`, `Pga3d(Pga3d)`, `Motor(Motor)`
  (GA-значения/версоры, сериализация коэффициентов). GPU/аудио-ресурсы — только
  generational handles, не сырые указатели.
- `Executor`: последовательный и параллельный (по слоям DAG) режимы, таргетное
  исполнение `run_to(roots)`, kind-уровневые и instance-уровневые `NodeKernel`,
  проверка контрактов входов/выходов.
- `TypeRegistry`: явные конвертеры; `Graph::connect_converting` атомарно
  вставляет узел-конвертер.
- `json.rs`: строгий RFC 8259 reader/writer (глубина, длина, дубли ключей,
  конечные числа) без `serde`.

### 2.2 Ассеты и запекание (`assets.rs`, `baking.rs`, `resource.rs`, `audio_asset.rs`)

- Версионированные little-endian форматы `TextureAsset` (RGBA8) и `MeshAsset`
  (v3: позиции + UV + опциональные нормали), собственный импорт PNG/BMP/TGA
  (`image.rs`), OBJ `v/vt/vn` (`assets.rs`), TrueType-шрифты/растеризация/
  атласы/`kern` (`font.rs`), упаковка `3PAK` (`pack.rs`), AssetManager с
  search paths/автозагрузкой/кэшем, GA-трансформации мешей (`MeshAsset::
  transformed(&Motor)`), валидация при загрузке, конкурентные кэши.
- `ResourceArena` — generational handles; устаревшие ссылки отклоняются.
- `baking.rs`: сбор зависимостей подграфа, исполнение через executor с
  кастомными kernel, сохранение результата в ассет, замена подграфа `AssetNode`
  и очистка неиспользуемых узлов.

### 2.3 Аудио (`audio*.rs`, `spatial.rs`, `dsp.rs`)

- `AudioSpec`/`AudioBuffer` — валидированные interleaved PCM (f32 32-bit float).
- `AudioProcessor` — минимальный real-time контракт: `prepare(spec)`,
  `process(&mut buffer)`, `reset()`. Реализации: `SineOscillator`, `WhiteNoise`,
  `Gain`, `Panner`, `BiquadProcessor`, `SpatialProcessor`.
- `AudioGraph` — линейная цепочка процессоров с явным `prepared`-состоянием,
  `process_block` без аллокаций, `render_to_asset`/`render_to_wav` (оффлайн тем
  же путём, что и реальное время).
- `Spatializer` — позы слушателя/источника на GA-моторах, затухание по
  обратному расстоянию, rear-attenuation, constant-power стерео-панорама,
  скорость звука и GA-`doppler_factor()` (T-042; gain-only `process` не
  ресемплирует — pitch-shift остаётся хосту/будущему ресемплеру).
- `audio_bridge.rs` — мостик core Graph ↔ `AudioGraph` (линейные цепочки и
  `AudioMixer`), `audio_asset.rs` — WAV/пресеты.
- `platform_wasapi.rs` / `platform_alsa.rs` — preallocated буфер, без
  аллокаций/локов в колбэке; ошибки возвращаются владельцу, stats lock-free.

Архитектурное решение: **не смешивать real-time аудио-граф с core Graph без
мостика.** Core Graph — детерминированный DAG значений; аудио-цепочка — строго
упорядоченная линейная обработка буфера в аудио-потоке. Связка делается через
узел-мостик, который на этапе `prepare` собирает `AudioProcessor`-стадии и
передаёт их в `AudioGraph`, не аллоцируя в колбэке.

### 2.4 Рендер (`render.rs`, `platform_gl.rs`)

- `render.rs` — платформенно-нейтральные контракты: камера (view/projection),
  материалы, render scene, owned command buffer с валидацией жизненного цикла,
  `Renderer` trait (upload/release ресурсов, render targets, submit),
  generational handles.
- `platform_gl.rs` — общий OpenGL-рендерер для WGL/GLX: GLSL 120 shader path
  (standard + lit с нормалями/Ламбертом) с fallback на fixed-function,
  RGBA8-текстуры, depth test, индексированные меши с UV/нормалями, camera/model
  матрицы (камера/позы — GA-моторы на границе `Mat4`), FBO offscreen-таргеты,
  `glReadPixels`; `shader.rs` — валидация/рефлексия/шаблоны GLSL.
- `headless.rs` — записывающий software-рендерер и виртуальный хост для CI.
- Направление развития: вытеснить fixed-function шейдерным пайплайном
  (собственный загрузчик/компилятор GLSL-материалов и/или собственный
  shader-язык в духе Werkkzeug `.asc`), сохранив контракт `Renderer`.

### 2.5 Платформа, хост, игра, UI

- `platform.rs`: `Window`, `GraphicsContext`, `AudioOutput`, `Platform`.
- Windows: Win32 (`user32`/`gdi32`) + WGL (`opengl32`) + WASAPI (`ole32`).
- Linux: X11 (`libX11`) + GLX (`libGL`) + ALSA (`libasound`).
- `native.rs`: `NativeHost` + `ClearApp`/`SceneApp` — портируемый game loop.
- `game.rs`, `ui.rs`, `input.rs`, `ui_text.rs`, `ui_core.rs`,
  `ui_immediate.rs`, `ui_ga.rs`, `ui_render.rs`, `ui_dock.rs`, `ui_hud.rs`,
  `ui_hud_anim.rs`, `ui_node_editor.rs`, `arena_demo.rs` — сцена/объекты,
  ввод, UI-примитивы/`layout_text`/`render_text_layout`, глифовые квады и
  `TextShaper`/DPI (`ui_text.rs`), общий UI-фундамент (`ui_core.rs` — ввод,
  ID/память, темы, DrawList с упорядоченными батчами и clip-стеком, роутер),
  immediate-виджеты (`ui_immediate.rs`), GA-геометрия UI (`ui_ga.rs`),
  headless software-рендер (`ui_render.rs`) и GL UI-батчи
  (`Renderer::submit_ui`), dock-модель (`ui_dock.rs`), retained HUD
  (`ui_hud.rs` + анимации/биндинги `ui_hud_anim.rs`), node editor view
  (`ui_node_editor.rs`), детерминированная логика арены (`arena_demo.rs`) и
  headless-симуляция Doodle Jump. Три UI-системы (editor immediate+dock,
  retained HUD, node editor) — отдельные фронтенды над `ui_core` (ADR-012);
  внутри UI-геометрия/трансформации переводятся на GA (T-053/`ui_ga.rs`, в
  т.ч. камера node editor), наружу в `UiDrawList` — пиксельная граница.
  Демо: `examples/arena_demo.rs` (DEMO-002 — 3D-арена + главное меню/HUD на
  реальном UI-стеке).
- `profile.rs` — кольцевой буфер фаз кадра и lock-free статистика аудио-колбэков.

### 2.6 Центральный математический аппарат: Geometric Algebra

По решению владельца продукта (ADR-011) центральный матаппарат 3Tone — **GA**
(в первую очередь PGA3D: точки/плоскости/моторы/бивекторы; расширяемые
сигнатуры GA11/CGA3D). Причина фундаментальна: **мультивектор — единый
контейнер геометрического объекта, а геометрическое произведение — единая
операция**; точка/направление/плоскость/прямая/окружность/сфера/ротор/мотор
суть блейды/грады/версоры одной алгебры, поэтому все объекты движка и их
взаимодействия (пересечения, проекции, расстояния, преобразования,
интерполяция) выражаются в одной системе без параллельных vector/quaternion/
matrix-формул. `Point`/`Plane`/`Motor` — семантические обёртки над
мультивекторами, `Mat4`/массивы — граница сериализации/GPU. Отсюда —
**кросс-доменные произведения**: геометрическое произведение звука на меш
пространства (или света на поверхность/материал) является осмысленной
операцией над GA-полями/объектами, а не метафорой; каждый оператор имеет
формальную спецификацию/инварианты/тесты (`docs/GA_OBJECT_ALGEBRA.md`,
T-047..T-051). Под GA адаптируются:

- геометрия/меши (вершины-точки, нормали/направления, преобразования моторами);
- сцена/камера/анимация (позы-моторы, иерархии, моторный slerp);
- свет/материалы (позиции/направления/плоскости через GA-операции);
- звук (позы listener/source, направления, затухание, панорама, Doppler);
- узлы графа/Value/DSL (мультивекторы как первоклассные значения);
- редактор/тулинг (GA-типы и операции).

`Vector3`/`Quaternion`/`Matrix4` (`math.rs`) — граница с GPU (матрицы
uniform'ов), файловыми форматами, platform/audio API и compatibility на время
миграции; новые внутренние API не должны быть quaternion/vector-центричными.
План: T-040 (ядро), T-041 (узлы/Value), T-042 (spatial/Doppler), T-043
(границы/конверсии), T-044 (сцена/камера/меши/свет/анимация), T-045 (звук),
T-046 (DSL/редактор). Развитие (30.12.2026): GA-ядро не жёстко PGA —
обобщённые предвычисленные алгебры PGA3D/CGA3D/Minkowski-STA (ADR-015,
`docs/GA_DIRECTIONS.md`, T-083..T-089): meet/join/фрустум, блейд-проекции,
GPU Motor-прототип, CGA3D-геометрия/зоны, CGA-спайк для тканей/мягких
тел/порезов, Minkowski/STA-исследование.

## 3. Наследие и что из него берём

| Легаси-источник | Идеи/требования | Куда переносим в Rust |
| --- | --- | --- |
| `3tone` C++ (`src/core`, `src/render`, `src/sound`, `src/game`, `src/ui`, `src/nodes`) | Архитектура узлов, типизированные порты, executor, baking, audio graph, 3D-спатиализация, UI/игровые узлы, DoodleJump | Уже перенесено в `lib.rs`, `runtime.rs`, `baking.rs`, `audio*.rs`, `render.rs`, `game.rs`, `ui.rs`; осталось: PNG/шрифты, шейдерный рендер, оставшиеся soundn/rendern узлы, UI-рендер |
| `gres/ArxTech` (`ArxCore`, `ArxOrxtr`, `ArxRender`, `ArxSound`, `ArxiVirz`, `ogon`) | Ядро оркестрации/задач, рендер/звук, визуальные узлы, варианты thread/task модели | Референс для будущих задач по task scheduler, потокам, сетевому/визуальному тулингу |
| `gres/Werkkzeug4`, `werkkzeug4CE`, `kkrieger-werkkzeug3` | Процедурный граф, `.ops`-описание узлов, shader-язык `.asc` / altona, packfile, v2m-синтезатор, kkrunchy-упаковка, крошечный рантайм | Референс для будущего shader-компилятора, формата описания узлов, упаковки ассетов, процедурных генераторов, аудио-синтеза |
| `gres/glfw` | Референс оконного/вводного слоя | Не используется: свои Win32/X11-адаптеры |
| `gres/WZ4*`, `Frangine` | Порты/эксперименты | Только справка |

**Лицензионная гигиена.** В `gres/` лежат проекты с разными лицензиями (BSD и
др.) и сторонние библиотеки. Код оттуда не копируется; допустимо изучение
алгоритмов, форматов и идей с последующей самостоятельной реализацией и
фиксацией происхождения в документации. Подробный разбор идей и пробелов —
в `docs/LEGACY_ANALYSIS.md`.

## 4. Ключевые ADR (решения и открытые вопросы)

| ID | Решение | Статус |
| --- | --- | --- |
| ADR-001 | Целевой язык — Rust, ed. 2021, MSRV 1.70, zero-deps ядро | Принято |
| ADR-002 | FFI только в `platform_*.rs`, `unsafe` изолирован | Принято |
| ADR-003 | Real-time аудио без аллокаций/локов/паник | Принято |
| ADR-004 | Граф: типизированные порты, версионированный JSON, атомарные мутации | Принято |
| ADR-005 | Графический бэкенд: сейчас общий fixed-function GL; цель — шейдерный пайплайн | В работе (план) |
| ADR-006 | Формат ассетов: собственные версионированные бинарные форматы; импорт PNG/OBJ и т.п. — отдельный конвертер | Принято, импорт не реализован |
| ADR-007 | Связка core Graph ↔ AudioGraph через мостик на `prepare`, не общий граф в колбэке | Принято |
| ADR-008 | Проприетарная лицензия; заменить MIT-наследие после ревизии | Открыто (решение владельца) |
| ADR-009 | Shader-язык: собственный DSL/компилятор vs GLSL | Открыто |
| ADR-010 | Редактор: собственная GUI-подсистема vs внешний тулинг | Открыто |
| ADR-011 | GA (PGA3D и обобщённые сигнатуры) — центральный матаппарат движка; vector/quaternion/matrix — только граница/совместимость | Принято |
| ADR-012 | UI: общий `ui_core`-контракт + отдельные фронтенды (editor/HUD/node graph); внутри UI — GA, наружу — пиксельная граница | Принято |
| ADR-013 | GA-объектная алгебра: GaValue/GaField/GaOperator, доменные роли, кросс-доменные произведения (звук × пространство, свет × материал) | Принято |
| ADR-014 | Анимация/риг на PGA3D-моторах: SkeletonAsset/Pose/Skinning/AnimationClip, DQS-blend, GPU LBS | Принято |
| ADR-015 | Обобщённое GA-ядро с предвычисленными алгебрами PGA3D/CGA3D/Minkowski-STA (не жёстко PGA); блейд-проекции, CGA-ткани/порезы как R&D | Принято (30.12.2026) |
| ADR-016 | GA Object/Operator/Field Architecture: canonical kernel (`ga_precomputed`), typed objects/context, typed unary/binary/multi operations + descriptors/compiled graph, field storage/interpolator split, domain operators (acoustics/lighting), GA UI adapters; legacy schema 1 сохранён | Принято (30.12.2026) |
| ADR-017 | **OGON (Open Graph Object Notation) — first-class формат** графов/сцен/ассетов/проекта редактора/IR/сценария; JSON — только явный внешний импорт/экспорт; legacy `#!agon` запрещён | Принято (01.01.2027); очистка JSON-fallback — T-302 |
| ADR-018 | **GA-native мультибекенд** (`ga_backend`) параллельно внешнему OpenGL-рендеру: собственный SSA IR `Cl(p,q,r)`, lowering, NVPTX/CUDA + AMDGPU/HSA нативные драйверы через `platform_*.rs`, CPU bytecode/parallel — только эталон/fallback; SPIR-V/Vulkan не используются (решение владельца 01.01.2027) | Принято; CUDA-драйвер T-304a/b в работе |
| ADR-019 | **Редактор — workbench + Project Manager + OGON-проект**: workspace-контексты, прямой viewport-манипулятор, папка проекта (`project.ogon`, `scenes/`, `assets/`, `scripts/`, `saves/`), RU/EN; слои Story/Developer IDE/Animation/Audio/Materials — следующие | Принято (01.01.2027); база принята живым прогоном |
| ADR-020 | **Кооперативное возведение локации**: host-authoritative сессия документа (`collab.rs`), lease/live-preview объектов, chunked snapshots, host autosave, presence; LAN-first (две машины), затем LAN/relay | Принято (01.01.2027); движковый слой готов, интеграция редактора T-288/T-289 в работе |

## 5. Тестирование и качество

- Unit-тесты в модулях (граф, JSON, baking, DSP, аудио, ассеты, рендер).
- Интеграционные CLI-тесты (`main.rs`): `validate-graph`, `run-graph`,
  `headless-smoke`, профили.
- Headless-путь как обязательный CI-минимум; нативные smoke и проверка пикселей
  (`native-render-check`) на Windows и Linux/Xvfb.
- Гейты: `fmt --check`, `clippy -D warnings`, `test --all-targets`, MSRV 1.70.
- Профилирование: `FrameProfiler`, `AudioStatsCell`; регрессии по аллокациям в
  real-time пути контролировать тестами/ревью.

## 6. Риски

1. **Разрастание scope легаси.** В `gres/` очень много кода; переносить только
   по одной подтверждённой задаче с критериями приёмки.
2. **Лицензионные примеси.** Не копировать код из референсов; вести
   `THIRD_PARTY.md`.
3. **Реальный GPU-путь.** Fixed-function GL достаточен для smoke, но не для
   целевого движка; нужен план перехода на шейдеры и современные контексты.
4. **Real-time аудио.** Любая новая стадия должна сохранять отсутствие аллокаций
   в `process`; тестировать `prepare`-контракт и ошибки.
5. **Платформенное покрытие.** macOS/консоли/мобильные пока stub; нужны
   адаптеры и CI-матрица.
6. **Лицензия.** MIT в `3tone/LICENSE` противоречит цели проприетарного
   продукта; зафиксировать решение до публичного релиза.

## 7. Обновление 01.01.2027: OGON-first, редактор, GA-backend, co-op, лимиты

### 7.1 Форматы
- **OGON — Open Graph Object Notation** (`ogon.rs`): узлы/гиперрёбра/порты/
  роли/атрибуты/ссылки/base64/метаданные/include/schema/templates/stream;
  строгий детерминированный парсер/сериализатор, лимиты, typed `OgonError`
  (RU), legacy `#!agon` отклоняется.
- Мосты OGON: `ogon_graph.rs` (`Graph/Value ↔ OGON` + CLI `inspect-ogon`,
  `convert-graph`, `.ogon` в `validate-graph`/`run-graph`), `native_scene.rs`
  (`NativeScene ↔ OGON`, `convert-scene`, `validate-scene`/`inspect-scene`
  принимают `.ogon`), `native_asset.rs` (`NativeAsset ↔ OGON`),
  `ga_backend/ogon_bridge.rs` (`Module ↔ OGON`), проект и локация редактора
  (`project.ogon`, `scenes/location.native.ogon`), сценарий (`scenario.rs`,
  OGON in progress T-294b).
- **Политика**: внутренние пути — только OGON; JSON остаётся явным внешним
  импортом/экспортом (CLI-конвертеры), без авто-fallback в редакторе/сессии
  (очистка — T-302).

### 7.2 GA-native мультибекенд
- `ga_backend/`: SSA IR `Cl(p,q,r)` (≤6D/64 блейда), lowering
  `GeomMul/Sandwich/Exp` + scalar, `ga_clifford` оракулы, RU/EN aliases,
  OGON IR bridge, `runtime` (CPU guards), `backend/cpu_simd.rs` (`3TBC`
  bytecode + batch/parallel fallback, `uses_simd=false`),
  `backend/nvptx.rs` (PTX 8.0 `sm_80`; kernel ABI — T-304b1),
  `registry.rs` (CPU/NVPTX, `Auto`/`Cpu`/`Nvptx`, typed
  `DriverUnavailable`), CLI `inspect-ga`/`run-ga`.
- **Утверждённая концепция**: собственный GA-native мультибекенд
  параллельно внешнему OpenGL-рендеру; вендорские нативные нотации/код —
  NVPTX/CUDA (`nvcuda.dll`, `cuModuleLoadData`) и AMDGPU/HSA (`/dev/kfd`/
  HIP) — являются GA-native аналогом SPIR-V/Vulkan, без прослойки
  Vulkan/SPIR-V. Реальные драйверы — только в `platform_*.rs`
  (`platform_cuda.rs` в работе T-304a), CPU — эталон/fallback.
- Статус и ограничения: `docs/GA_BACKEND_STATUS.md`.

### 7.3 Редактор и CJM
- `examples/editor`: workbench (World/Nodes/Location/Rigging/Assets/
  Diagnostics), Outliner/Viewport/Inspector/bottom dock, прямой
  viewport-манипулятор (picking, гизмо Move/Rotate/Scale, snap,
  Local/Global, Inspector, undo/redo), Project Manager (`project.ogon`,
  `scenes/`, `assets/`, `scripts/`, `saves/`, recent, `--project`),
  Location OGON save/load, RU/EN, 1024×640/1280×800.
- CJM-прорехи и целевые слои (Project Manager, Story/Scenario IDE,
  Developer Code IDE, Animation/Audio/Materials/Assets, Play-in-editor,
  «свой GA-блендер»): `docs/CJM_PRODUCT_GAPS.md`.

### 7.4 Кооперативное возведение локации
- `collab.rs` (v3): host-authoritative сессия документа — `Hello/Welcome`,
  `Presence`, `Edit→Commit/Reject`, `Resync`, `Heartbeat`, роли
  Host/Editor/Viewer, lease объектов (`LeaseRequest/Granted/Denied/
  Release`), live `Preview` вне ревизий, chunked snapshot до 4 MiB
  (`SnapshotBegin/Chunk/End/Nack`, TTL/повтор), host-local
  `apply_local_edit`/`replace_document`, typed ошибки/события.
- `location_ops.rs`: `LocationOp` (`SetTransform`, `SetObjectConfig`,
  `CreateObject/DeleteObject`, `SetObjectLayer`, `SetSceneMeta`, host-only
  `ResetScene`), строгий бинарь-кодек `3LOC` v1, транзакционное
  применение/валидация, inverse/undo, `LocationDocument` как
  `CollabDocument` (OGON snapshot).
- `platform_net.rs`: `UdpSocket`/`NetTransport`, `local_ipv4_addresses()`,
  реальный UDP smoke для collab. LAN-интеграция в редактор (host/join
  `--session-*`, lease/preview/presence, автосейв) — T-288/T-289 в работе;
  концепция — `docs/LOCATION_COOP_DESIGN.md`.

### 7.5 Сценарий (Story)
- `scenario.rs` (T-294a): `ScenarioDocument` — локализованные тексты,
  главы/сцены/цели/переменные/диалоги (`DialogueGraph`), ветвление
  `next_scenes`, валидация/запросы/достижимость. OGON-сериализация —
  T-294b; Story IDE — отдельный слой.

### 7.6 Лимиты
- Аудит и принцип: `docs/LIMITS_AUDIT.md` — safety-пределы сохраняются;
  искусственные dev/art-лимиты подняты (rig joints 64→256, environment/
  terrain/texture, audio, dialogue/DSL, mesh/morph/FBX/assets, animation,
  materials/lighting/acoustics, editor). Остаются: GPU palette 64
  (документировано; influences 4/8 — T-296b), JSON cleanup T-302,
  `ProjectLimits`-конфиг, финальные гейты.

### 7.7 Тестирование/гейты
- Последний полный зелёный срез: 01.01.2027 17:47 GMT+3 (2167 lib tests,
  13 bins, examples 11/113/43/48, fmt/clippy/MSRV/doc/native smoke ok).
- Волна 18:00–22:00 (OGON/Project Manager/лимиты/collab/Scenario/GA
  registry/PTX/platform_cuda) имеет модульные отчёты, но **финальные
  полные гейты ещё не запускались**; см. `docs/shifts/2026-01-01.md`,
  `docs/RELEASE_READINESS.md`, `docs/PARALLEL_TRACKS.md`.
