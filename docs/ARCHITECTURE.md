# 3Tone — архитектура движка

Статус: рабочая версия владельца продукта (29.12.2026).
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
   одинаковы на Windows/Linux/macOS/консолях/мобильных.

## 2. Слои и модули Rust-крейта (`3tone/rust/src`)

```
L6 Tooling/CLI     main.rs, examples.rs, profile.rs
L5 Game/UI/Input   game.rs, ui.rs, input.rs, resource.rs
L4 Render          render.rs, platform_gl.rs (общий GL-рендерер)
L3 Audio           audio.rs, audio_nodes.rs, audio_graph.rs, audio_asset.rs,
                   spatial.rs, dsp.rs
L2 Assets/Graph    lib.rs (Graph), runtime.rs (Executor/Value), nodes.rs,
                   factory.rs, types.rs, baking.rs, assets.rs, json.rs, math.rs
L1 Platform        platform.rs (контракты: Window/GraphicsContext/AudioOutput),
                   platform_win32.rs, platform_wasapi.rs, platform_x11.rs,
                   platform_alsa.rs, platform_gl.rs, headless.rs, native.rs
L0 Core            std только; типы ошибок, контракты, детерминизм
```

### 2.1 Ядро графа (`lib.rs`, `runtime.rs`, `types.rs`, `factory.rs`, `nodes.rs`)

- `Graph`: стабильные `NodeId`, узлы с объявленными типами входов/выходов и
  параметрами; атомарные мутации (откат при ошибке), отказ от циклов, проверка
  типов портов, один источник на вход, детерминированный топологический порядок.
- `Value`: `bool`, `integer`, `number`, `vec2/3`, `quaternion`, `matrix4`, `text`,
  `bytes`, `Texture(Arc<...>)`, `Mesh(Arc<...>)`. GPU/аудио-ресурсы — только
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
  (v2: позиции + UV), валидация при загрузке, конкурентные кэши.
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
- `Spatializer` — позиция/ориентация слушателя, позиция источника, затухание по
  обратному расстоянию, rear-attenuation, constant-power стерео-панорама.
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
- `platform_gl.rs` — единый фиксированный OpenGL-рендерер для WGL/GLX:
  RGBA8-текстуры, depth test, индексированные меши с UV, camera/model матрицы,
  FBO offscreen-таргеты, `glReadPixels`.
- `headless.rs` — записывающий software-рендерер и виртуальный хост для CI.
- Направление развития: вытеснить fixed-function шейдерным пайплайном
  (собственный загрузчик/компилятор GLSL-материалов и/или собственный
  shader-язык в духе Werkkzeug `.asc`), сохранив контракт `Renderer`.

### 2.5 Платформа, хост, игра, UI

- `platform.rs`: `Window`, `GraphicsContext`, `AudioOutput`, `Platform`.
- Windows: Win32 (`user32`/`gdi32`) + WGL (`opengl32`) + WASAPI (`ole32`).
- Linux: X11 (`libX11`) + GLX (`libGL`) + ALSA (`libasound`).
- `native.rs`: `NativeHost` + `ClearApp`/`SceneApp` — портируемый game loop.
- `game.rs`, `ui.rs`, `input.rs` — сцена/объекты, ввод, UI-примитивы и
  headless-симуляция Doodle Jump.
- `profile.rs` — кольцевой буфер фаз кадра и lock-free статистика аудио-колбэков.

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
