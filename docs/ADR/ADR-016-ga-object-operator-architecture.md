# ADR-016 — GA Object / Operator / Field Architecture

Статус: **принято** 30.12.2026 владельцем продукта (адаптировано из проекта
ChatGPT ADR-016, сверено с фактическим `main` и нашими текущими правками;
часть формулировок уточнена, ссылки/номера строк из внешнего черновика не
копировались). Основание: ADR-011, ADR-013, ADR-015,
`docs/GA_OBJECT_ALGEBRA.md`, `docs/GA_ARCHITECTURE_REVIEW.md`,
`docs/GA_DIRECTIONS.md`, фактические модули `3tone/rust/src/`.

## A. Контекст и рамка

GA — центральный математический аппарат 3Tone (ADR-011), но сейчас есть
разрыв между:
- **каноническим math-ядром** (`ga.rs` + `ga_precomputed.rs` — две
  реализации таблиц/операций; parity/fuzz уже добавлены T-096 ч.1);
- **типизированной объектной/операторной моделью** (`GaValue { Pga3d,
  DomainRole }`, плотный `GaField`, унарный `GaOperator`, без алгебры/градов/
  единиц/контекста, `with_role` — unchecked relabel);
- **подсистемами** (анимация/скиннинг/камера/звук/свет/акустика используют
  `Motor`/`Pga3d`, но UI Core — на `Vec2`/`Rect`/`Transform2D`, граф — на
  `Vec<Value>`/`String`-ошибках, доменные вычисления не оформлены как общие
  операторы).

Два уровня истины: **математическая спецификация** должна быть одна;
**исполняемых kernels** может быть несколько (generic reference +
специализированные hot-path), если они проходят parity. GA не заменяет
физические модели (акустика/свет/физика), а даёт им общий геометрический
язык. Не всё в движке — мультивектор: аудиобуферы, текстуры, ID, RGB,
материалы и скаляры сохраняют естественные типы; GA — для геометрии,
пространственных состояний, преобразований и геометрически определяемых
полей.

## B. Решения (D-016-01..D-016-10)

| ID | Решение |
|---|---|
| D-016-01 | `ga_precomputed` — канонический источник сигнатур, нумерации блейдов и таблиц; `ga.rs` — специализированные типы/kernels, не независимая математическая спецификация. |
| D-016-02 | `Pga3d`, `Motor`, `Cga3d`, `Ga10`, `Ga11`, `Minkowski3p1` сохраняются как публичные конкретные типы с фиксированными массивами; не заменяются одним runtime-enum/`Multivector<A>` (MSRV 1.70 + layout/performance). |
| D-016-03 | Алгебра/представление, геометрический тип, предметная семантика и контекст (frame/units/time) — разные оси типизации. |
| D-016-04 | `GaValue` и его JSON schema 1 сохраняются как compatibility API; новый typed-слой вводится аддитивно с явными конверсиями и отдельной schema 2. |
| D-016-05 | `with_role` остаётся legacy unchecked relabel (не source-breaking); новый код не использует его как доменную конверсию; добавляем `relabel_unchecked`/безопасные typed-конверсии; deprecate — после миграции. |
| D-016-06 | Операции — типизированные входы/выходы (`&mut Output`, без обязательных временных аллокаций); декларативный `OperationDescriptor` отделён от исполняемого kernel. |
| D-016-07 | Static dispatch для hot path; registry/dynamic dispatch — только граф/редактор/подготовка; в горячем исполнении нет поиска по HashMap/именам. |
| D-016-08 | Поле = семантический контракт + storage + sampler + interpolator + operator; текущий `GaField` остаётся dense PGA-backend с прежней семантикой/JSON. |
| D-016-09 | Доменные операторы (акустика/свет/деформация/коллизии) имеют явную физическую семантику, единицы, инварианты и детерминизм; GA не «магия» произведения. |
| D-016-10 | GPU/файлы/platform — явные boundary-конверсии; матричный GPU-путь сохраняется до parity/benchmark-гейтов T-085/T-086/T-091. |

Правило зависимостей: нижний слой не знает о верхнем (`ga.rs`/`ga_precomputed`
не импортируют `DomainRole`, акустику, UI или граф).

## C. Слои

1. **Canonical algebra specification** — сигнатуры, блейды, метрика,
   таблицы произведений/инволюций, grades (`ga_precomputed.rs`).
2. **Specialized GA execution** — `Pga3d`, `Motor`, `Cga3d`, `Ga11`, `Ga10`,
   `Minkowski3p1`, blade kernels/таблицы; `ga.rs` специализированные
   hot-path типы и геометрические операции; `cga.rs` CGA3D-геометрия.
3. **Geometric object model** — представления, `GeometryKind`/`GradeMask`,
   semantic marker types, `ObjectContext` (frame/units/time).
4. **Operator system** — `UnaryOperation`/`BinaryOperation`/`MultiOperation`,
   `OperationDescriptor`, `CompiledOperation`, композиция, категории ошибок.
5. **Domain semantics / engine adapters** — Animation, Audio, Lighting,
   Physics, UI, Renderer; доменные операторы используют слои 1–4, но
   сохраняют свои физические модели и форматы.

## D. Ключевые контракты

### D1. Ядро (T-096)
- `AlgebraSpec`/`AlgebraDescriptor` с `const`-таблицами — уже есть в
  `ga_precomputed.rs` (T-084); T-096 ч.1 (30.12.2026, `12ea19e`) добавил
  parity/fuzz-тесты и зафиксировал каноническое направление.
- Следующий шаг: перевести общие математические операции `ga.rs` на
  канонические таблицы/общие reference-функции, оставив специализированные
  `Motor`/PGA/CGA kernels; удалять дублирующие таблицы только после parity.
- Инварианты: один descriptor на сигнатуру; одинаковые базис/битовая
  нумерация; `PGA3D=(3,0,1)`, `CGA3D=(4,1,0)`, `Minkowski3p1=(3,1,0)`;
  `Motor` = unit even versor; hot path без `dyn`/`HashMap`/`Vec`-аллокаций;
  generic reference == specialized kernel в документированном допуске;
  parity/fuzz (детерминированный PRNG, фиксированный seed), exhaustive
  blade-product/involution parity, MSRV 1.70, zero-deps.
- Не менять layout/публичные API `Pga3d`/`Motor`/`Cga3d`; не заменять их
  generic-типом.

### D2. Объектная модель (T-097-A)
- Конкретные тонкие wrapper-типы для горячих сущностей (`Point3`, `Plane3`,
  `Direction3`, `Line3`, `MotorPose`, `CgaPoint3`, `CgaSphere3` и т.п. по
  мере реального использования), плюс статические маркеры алгебр
  (`Pga3dAlgebra`, `Cga3dAlgebra`, ...) и runtime descriptor ID для
  графа/сериализации.
- `GeometryKind`/`GradeMask`: разрешённые грады + геометрические инварианты
  (grade mask сам по себе не доказывает, что это точка/сфера/мотор).
- `SemanticTag` — расширяемые marker types со стабильными ID/версиями, а не
  giant enum; semantic не меняет алгебру и коэффициенты.
- `ObjectContext`: компактные `FrameId`, `UnitSystemId`, `ClockId`,
  `TimePoint`; размерности — отдельная минимальная модель (`Dimension`/
  `Quantity`) для доменных операторов, не привязанная к каждому
  мультивектору; мировые единицы — произвольные world units с явной
  конверсией в физические (метры/секунды) на границе доменного оператора.
- JSON: legacy `GaValue` schema 1 не меняется; typed object schema 2
  (algebra/geometry/semantic+version/frame/unitSystem/time/coeffs) — строгая
  проверка длины/конечности, без Rust type names/указателей.
- `GaValue` совместимость: `try_as_point`/`try_as_plane`/... +
  `to_legacy_ga_value`; `with_role` — только legacy unchecked relabel.
- Уточнение объёма: первая итерация — PGA3D/CGA3D и реально используемые
  wrappers; не переписывать `runtime::Value` и JSON-графы целиком.

### D3. Операторы (T-097-A/T-098)
- `UnaryOperation`/`BinaryOperation`/`MultiOperation` с `validate` +
  `execute(..., &mut Output)`; многовходовые — типизированная структура
  входов (`&'a ...`), не `&[Value]` в предметном ядре.
- `OperationDescriptor` — статическое описание (id, version, inputs/outputs,
  determinism policy, allocation policy, invariants); не содержит closure/
  function pointers; сериализуется/проверяется графом.
- `CompiledOperation`/`kernel_index` — разрешение при подготовке графа;
  hot execute не ищет по имени/registry/`HashMap`.
- Ошибки: категории Algebra/Geometry/Context/Operator/Field/Domain, единый
  enum только на границе executor/графа; строки — на границе редактора/CLI.
- Граф: уровни A (Algebra: Product/Wedge/Contraction/Reverse/Grade/
  Normalize), B (Geometry: Transform/Meet/Join/Project/Reflect/Distance),
  C (Domain: AcousticPropagation/Lighting/Deformation). Legacy-узлы
  (`GaValueFromPga3d`/`GaValueToPga3d`/`GaFieldSample` и т.п.) остаются
  адаптерами; новые узлы проверяют типы/алгебру/семантику/frame/units/
  версию до исполнения. `NodeKernel` с `Vec<Value>`/`String` не является
  real-time контрактом.
- Уточнение к предыдущему обзору: в проекте уже есть предметные
  многовходовые вычисления (`ga_acoustics` — source/listener/space/material →
  paths; `ga_lighting` — light/surface/material/occluders → shading), но нет
  общей типизированной системы декларации/валидации/композиции/регистрации/
  исполнения — её и закрывают T-097/T-098/T-099.

### D4. Поля (T-097-B/T-099/T-092)
- Разделение: `FieldDescriptor` (semantics/domain/frame/units/type),
  `FieldStorage` (dense/sparse/tiled/analytic), `FieldSampler`
  (position/time → `&mut T`), `FieldInterpolator` (тип-специфичная
  интерполяция!), `FieldOperator`.
- **Нельзя** линейно интерполировать коэффициенты произвольного
  мультивектора как геометрический объект: `Motor` — unit/Study-корректный
  метод, `Point` — аффинная интерполяция + построение точки, `Plane` —
  нормализация/вырожденность, `Sphere` — конформная нормировка/радиус;
  coefficient-wise — только явно для general multivector.
- `GaField` остаётся dense PGA-реализацией с прежними clamp/nearest/
  trilinear semantics и JSON; новые storage/sampler вводятся аддитивно;
  `AnalyticFieldStorage` — статически типизированный evaluator, без
  `Box<dyn Fn>` в hot path; текущий `GaField` не объявлять целиком
  real-time storage без оговорок (создание/владение — вне кадра, sampling —
  без аллокаций).

### D5. Доменные операторы (T-099)
- **T-099-A AcousticPropagation (первый PoC):** входы — source/listener
  `Motor`, `AcousticSpace`, `AcousticMaterial`, `AcousticOptions`; PGA3D;
  выход — пути (`distance`, `delay`, `amplitude`, `phase`,
  `reflection_order`, `occluded`) с явными единицами (world units → метры
  для физической задержки); preconditions/invariants/passivity/
  deterministic order; текущий `ga_acoustics.rs` — oracle, не переписывать
  с нуля; разделить offline/preparation `AcousticPropagation` и
  `AcousticRuntimeParameters` (фиксированные слоты) → `AudioGraph`;
  никакого tracing/`Vec`/registry в `process_block`.
- **T-099-B Lighting:** входы — light sources/surface/material/occluders/
  options; PGA3D-геометрия + CPU reference (Lambert/Blinn–Phong/HDR/
  shadows); GPU получает компактные параметры/шейдерный путь и проверяется
  parity/benchmark; материалы/RGB/интенсивности — не мультивекторы;
  `ga_lighting.rs` — oracle, не ломать.
- Тестовая матрица: direct/1–2 отражения/окклюзия/нулевой коэффициент/
  полное пропускание/passivity/truncation/frame/unit mismatch/replay/no
  partial mutation; свет — Lambert/attenuation/Blinn–Phong/shadow/bias/
  degenerate/HDR.

### D6. UI (T-100)
- `ui_ga.rs` уже моделирует 2D-геометрию (включая `T*R*S` и non-uniform
  scale; семейство не замкнуто относительно произвольной композиции с
  вращением — нельзя просто заменить `Transform2D` на `Motor`).
- Постепенно: typed UI geometry façade → hit-test → clip → pan/zoom →
  node editor → dock; сохранять `UiDrawList`/`UiVertex`/`ClipRect`/
  pixel-output и публичный UI API; текст/глифы/текстуры/RGB — не GA.
- Parity против старых `Rect`/`Transform2D`, тесты на y-down rotation,
  identity/translate/rotate/scale/T*R*S/non-uniform/inverse/clip/hit-test,
  benchmark на тысячах hit-test.

## E. Решения владельца по открытым вопросам (30.12.2026)

1. `GaValue`: schema 1 не трогать; новый typed-слой — schema 2 (вариант B).
2. Семантика: marker types + стабильные ID, без giant enum (B).
3. Единицы мира: произвольные world units с явной конверсией в физические
   на границе доменного оператора (B).
4. Детерминизм: политика фиксируется в `OperationDescriptor`
   (`BitExact` для CPU reference / `StableWithinTolerance` для GPU /
   `BackendDependent`), не одна глобальная (C).
5. Registry: встроенные + расширения редактора, но не в hot paths (B).
6. Frame: `FrameId` + контракт иерархии/конверсии (без полной реализации
   иерархии в первой итерации; иначе Context-валидация формальна) (B
   поэтапно).
7. Typed wrappers: сначала внутренние/стабилизация контрактов, затем
   публичные (A).
8. `with_role`: оставить legacy сейчас, пометить unchecked, deprecated
   после миграции (B).

## F. План миграции и критерии приёмки

- **Этап I (T-096):** parity baseline (сделано ч.1), затем перевод общих
  операций `ga.rs` на канонические таблицы; specialized kernels сохранить;
  удалять дубли только после parity; откат — вернуть прежний kernel.
- **Этап II (T-097-A/B):** аддитивные typed wrappers/context/operators/fields
  в `ga_field.rs` (или новых модулях) с сохранением legacy API/JSON;
  T-097-A (object/operator contract) и T-097-B (field contracts) — только
  после утверждения общего `ObjectContext`/`FieldDescriptor`.
- **Этап III:** T-090/T-091 (SceneQuery/аналитические запросы) и T-098
  (graph nodes на T-097) — параллельно; T-090: `Motor` — единственный
  источник истины позы, CGA — адаптеры/запросы, без двух копий позы.
- **Этап IV (T-099-A→B):** акустика (на базе `ga_acoustics`), затем свет
  (на базе `ga_lighting`); старые API остаются oracle до parity.
- **Этап V (T-100):** UI-адаптеры/parity, не переписывание `ui_core`
  целиком.
- **Этап VI:** `cargo +1.70 check`, полный тест-набор/headless, parity
  CPU/GPU, allocation/unsafe audit, benchmark, JSON backward compatibility,
  реальный end-to-end FBX→rig→animation→render (T-062h/T-062e), без
  регрессий.

**Что не трогать:** `Motor`/`Pga3d` API и соглашения; CGA-конвенции;
`GaValue` schema 1; `GaField` sampling/JSON; `animation_controller.rs`
(no dyn/alloc в `update`); `skeleton.rs`/`skinning.rs` Motor palette без
parity; `render.rs` Mat4-boundary до T-085/T-086/T-091 гейтов;
`audio_graph.rs::process_block` (никакого tracing/JSON/registry/alloc);
`ui_core` публичный API до стабилизации; `fbx.rs`/`fbx_rig.rs` конвенции
bind-space/осей.

## G. Связь с задачами

- **T-096** — каноническое GA-ядро (ч.1 parity/fuzz сделана `12ea19e`;
  осталось делегирование общих операций `ga.rs`/удаление дублей таблиц).
- **T-097** — typed object/field/operator model (в работе; разбить на
  T-097-A object/operator и T-097-B fields после общего контракта).
- **T-090/T-091** — единая сцена PGA+CGA/SceneQuery и аналитические
  запросы/свет.
- **T-098** — GA-операторы графа (уровни A/B/C, compiled execution).
- **T-099** — доменные операторы: T-099-A AcousticPropagation, T-099-B
  Lighting.
- **T-100** — GA UI Core (адаптеры/parity поверх `ui_ga`).
- **T-085/T-086/T-092/T-093/T-094/T-095** — оптимизации/поля/рендер/
  research (без расширения сигнатур до стабилизации ядра).
