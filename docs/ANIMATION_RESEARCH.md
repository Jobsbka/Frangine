# Исследование анимационной системы и рига для движка 3Tone

> **Статус:** исследование владельца продукта (30.12.2026), код движка не
> менялся. Итог синтеза трёх независимых источников + собственной проверки
> фактов по коду и реальному `cat.fbx`.
> **Дата:** 2026-12-30.
> **Источники:** DeepSeek web-чат «PGA3D анимация» (75 веб-страниц, 36k
> символов, сохранён в `%TEMP%\opencode\gui\ds_anim_answer.txt`); ChatGPT
> web-чат «Исследование рига и анимации» (112k символов, `gpt_anim_answer.txt`);
> Arena Agent PR (ветка `arena/8fc8073b-frangine`, коммит `d5fc22e`,
> `docs/ANIMATION_RESEARCH.md` — 79k символов; исходный черновик); собственный
> разбор `fbx.rs`, `ga.rs`, `ga_animation.rs`, `assets.rs`, `mesh_import.rs`,
> `shader.rs`, `platform_gl.rs`, `render.rs` и бинарного `cat.fbx`.
> **Язык:** русский, технические термины — на английском (как принято в движке).
> **Контекст:** движок 3Tone на Rust, zero third-party dependencies (только
> `std`), MSRV 1.70, edition 2021, `unsafe` только в `platform_*.rs`,
> типизированные ошибки (`Display` + `Error`), детерминизм и headless-тесты
> обязательны. Центральный мат. аппарат — геометрическая алгебра PGA3D
> (`Pga3d`, `Motor` — unit even versor: rotation + translation, geometric
> product / sandwich, `apply_point`, `transform_direction`, `slerp`).
> Сцена/камера/меши/свет/звук уже на GA-моторах; `Vector3` / `Quaternion` /
> `Matrix4` / `Mat4` — только граница GPU / файлов / платформ. Уже есть
> `ga_animation.rs`: `MotorTrack` / `MotorKeyframe` / `Easing` (ключевые кадры
> моторов с детерминированной выборкой и `slerp`; внутри `Motor::slerp` пока
> использует quaternion-совместимость для вращения и линейную интерполяцию
> мирового переноса — см. §4.2 и OQ-02).
> Ассеты: `MeshAsset` v3 (позиции/нормали/UV, индексы; `Vertex3 {position, uv}`
> + отдельный `normals: Option<Vec<[f32;3]>>`), `mesh_import.rs` (канонические
> оси: RH, +Y up, −Z forward, метры, UV top-left, CCW; `CoordinateSystem`
> RH/LH Y-up/Z-up, `MeshImportOptions{source, unit_scale, flip_v}`, конвертация
> через GA, разворот winding при смене рукости), бинарный FBX 7.x importer
> `fbx.rs` (версии 7100..=7700; 32/64-битные заголовки узлов, свойства
> Y/C/I/F/D/L/S/R, массивы f/d/l/i/b raw/zlib через собственный inflate,
> лимиты; читает Objects/Geometry Mesh: Vertices, PolygonVertexIndex,
> LayerElementNormal/UV с маппингами; Model Lcl Translation/Rotation/Scaling
> и Connections OO как метаданные; R-блобы embedded media проверяет по
> границам и пропускает без копирования/аллокации).
> Рендер: OpenGL через свой WGL/GLX адаптер (GLSL 120/330 shaders), lit-путь
> (`standard_material_shader_lit`: `a_position`, `a_uv`, `a_normal`,
> `u_model`/`u_view`/`u_projection`), renderer `submit_ui`; CPU-эталоны;
> real-time цикл без аллокаций в горячем пути.
> UI/аудио свои; DEMO-002 — 3D арена; следующая цель DEMO-003 — маленькая
> изометрическая RPG с персонажами, диалогами, звуком, динамическим светом
> и частицами.
>
> **Проверено на реальном `cat.fbx` (30.12.2026, собственный разбор бинарного
> файла, а не предположение):**
> - версия **7400**, размер **202 347 404 байт**, создатель
>   `Blender (stable FBX IO) - 4.2.3 LTS - 5.12.4`;
> - `Objects`: 1 `Geometry` (`material\x00\x01Geometry`, subtype `Mesh`),
>   1 `Model` (`material\x00\x01Model`, subtype `Mesh`), 1 `Material`,
>   4 `Texture`, 4 `Video`; **нет** `Deformer`, `Skin`, `Cluster`, `LimbNode`,
>   `NodeAttribute`, `Pose`, `AnimationStack`, `AnimationLayer`,
>   `AnimationCurveNode`, `AnimationCurve`;
> - геометрия: 382 588 control points (`Vertices`), 1 470 774 polygon vertex
>   (`PolygonVertexIndex`), слои `LayerElementNormal`, `LayerElementUV`,
>   `LayerElementTangent`, `LayerElementBinormal`, `LayerElementMaterial`;
>   нормали/UV — `ByPolygonVertex`/`IndexToDirect` (наш `fbx.rs` читает
>   первый слой нормалей/UV и даёт 1 470 774 выходных вершины);
> - `GlobalSettings`: `UpAxis=1` (+Y), `FrontAxis=2` (+Z), `CoordAxis=0` (+X),
>   `UnitScaleFactor=1.0`, `OriginalUnitScaleFactor=1.0`,
>   `TimeSpanStart=0`, `TimeSpanStop=46186158000`;
> - `Model`: `Lcl Scaling = (100, 100, 100)`, `Lcl Rotation ≈ (-4.3e-6, 0, 0)`,
>   `Lcl Translation` не задан (0); **итоговый канонический масштаб =
>   LclScaling(100) × UnitScaleFactor/100 (0.01) = 1.0**, то есть вершины
>   cat.fbx уже в метрах (рост модели ≈ 1.07 м: локальные −0.449..0.618 —
>   это метры после сокращения 100 и 0.01); нельзя «ещё раз делить на 100»;
> - 4 встроенных PNG в `Video/Content` (R-блобы 85.8 / 37.6 / 19.4 / 16.4 MiB:
>   base color, normal, roughness, metallic; 8192×8192);
>   `Material`/`Texture`/`Video` связаны, но `fbx.rs` их пока не извлекает
>   (T-062b).
>
> **Вывод по `cat.fbx`:** это **статический меш без скелета, весов и анимаций**.
> Он валидирует только mesh-путь (`fbx.rs` + `mesh_import.rs`: оси/единицы/
> масштаб/winding/UV/нормали, пропуск R-блобов). Для рига/скиннинга/анимаций
> нужны **новые FBX-фикстуры** (T-062c..e и T-070..T-076); строить фиктивный
> `SkeletonAsset` из `cat.fbx` нельзя.
> **Не MVP (30.12.2026):** термин «MVP» в этом документе — только метка первого
> этапа поставки, а не одноразового/урезанного решения. По `Constant.txt` и
> решению владельца цель — production-grade движок/инструментарий; лимиты
> 64 сустава / 4 влияния / uniform-палитра — начальные границы с типизированными
> ошибками и планом расширения (UBO/texture, JOINTS_1, >128 костей, другие
> бэкенды). Опорная машина и WSL-план — `docs/ENVIRONMENT.md`.
---

## Содержание

- [0. Краткий вывод](#0-краткий-вывод)
- [1. Индустриальные подходы к ригу и скиннингу](#1-индустриальные-подходы-к-ригу-и-скиннингу)
- [2. Форматы и импорт: FBX 7.x, glTF 2.0, OBJ](#2-форматы-и-импорт-fbx-7x-gltf-20-obj)
- [3. Runtime-архитектура: SkeletonAsset / Pose / Skinning](#3-runtime-архитектура-skeletonasset--pose--skinning)
- [4. Анимационные данные и рантайм](#4-анимационные-данные-и-рантайм)
- [5. Процедурная анимация и IK](#5-процедурная-анимация-и-ik)
- [6. Ограничения 3Tone](#6-ограничения-3tone)
- [7. Поэтапный план production-grade инкрементов и DEMO-003](#7-поэтапный-план-production-grade-инкрементов-и-demo-003)
- [8. Открытые вопросы и рекомендации (ADR-кандидат)](#8-открытые-вопросы-и-рекомендации-adr-кандидат)
- [Приложение A. Глоссарий](#приложение-a-глоссарий)
- [Приложение B. Источники](#приложение-b-источники)
- [Приложение C. Чеклист приёмки документа](#приложение-c-чеклист-приёмки-документа)

---

## 0. Краткий вывод

1. **Скелет = дерево суставов (joints), а не «костей».** Трансформы действуют
   на joints; bone — это просто отрезок между двумя joints. Храним joints
   в топологическом порядке (parent перед child), parent — индексом/offset,
   локальные трансформы — моторами `Motor` (PGA3D), мировые — аккумуляцией
   `W_j = W_parent * L_j`.
2. **Скиннинг:** CPU-эталон реализует **PGA-LBS** (взвешенная сумма
   преобразованных точек: `v' = Σ w_ij · (S_ij · v · ~S_ij)`) и **PGA-DQS /
   motor-blend** (взвешенная сумма моторов после sign alignment + проекция
   на многообразие unit-моторов: `||q_r||=1`, `⟨q_r,q_d⟩=0`, затем один
   sandwich). DQS убирает candy-wrapper и лучше сохраняет объём, но даёт
   joint-bulging и не представляет scale/shear; LBS — дефолт для
   совместимости и scale, DQS — основной rigid-режим персонажей. На GPU:
   на первом этапе — LBS matrix palette (GLSL 120/330), предпочтительный путь для
   персонажей — motor/DQ palette (8 f32 на сустав, T-077). Оба режима
   выражаются одним `Motor` — главный аргумент за PGA3D (см. §1.3, §8).
3. **FBX для скелета:** читать `Objects/Model (LimbNode)` + `NodeAttribute
   (LimbNode)` (иерархия), `Objects/Geometry (Mesh)` → `Deformer (Skin)` →
   `Deformer (Cluster)` (`Indexes`, `Weights`, `Transform` = global bind
   mesh-узла, `TransformLink` = global bind сустава, `TransformAssociateModel`,
   `LinkMode`; связь на `LimbNode` через `Connections`), `Pose (BindPose)` как
   контрольный источник, `AnimationStack` → `AnimationLayer` →
   `AnimationCurveNode` (`OP` на `Lcl Translation` / `Lcl Rotation` /
   `Lcl Scaling`) → `AnimationCurve` (`KeyTime` i64, `KeyValueFloat`,
   `KeyAttrFlags`, `Default`). Время: `KTime = 46186158000` тиков/сек;
   единицы: `GlobalSettings/UnitScaleFactor` (1 = см, 100 = м) **плюс**
   `Model Lcl Scaling` (в `cat.fbx` `UnitScaleFactor=1.0`, `Lcl Scaling=100`
   → итог 1.0); оси: `UpAxis`/`FrontAxis`/`CoordAxis` (+Sign) или
   `Original*`. `cat.fbx` скелета/анимаций **не содержит** (см. шапку) —
   нужны фикстуры.
4. **Runtime:** `SkeletonAsset` (immutable, из импорта) + `Pose` (mutable,
   preallocated, без аллокаций) + `Skinning` (CPU-эталон + GPU bone palette).
   GPU: uniform array `mat4 uBone[64]` (базовый лимит 64 сустава с проверкой
   `GL_MAX_VERTEX_UNIFORM_VECTORS`; расширение до 128+ через UBO/texture,
   64 — не архитектурный потолок), GLSL 120/330, skinning в
   **model space** (до `modelViewProjection`), нормали — тем же blended
   rotation. CPU-эталон на `Motor` обязателен для headless-тестов и
   детерминизма.
5. **Анимация:** клипы = треки `MotorTrack` (уже есть в `ga_animation.rs`)
   + новые треки rotor/translation/scale/morph; интерполяция `step`/`nlerp`/
   `slerp`; **уточнить семантику**: существующий `Motor::slerp` — это
   shortest-arc вращение (через Quaternion-совместимость) + линейный
   мировой перенос, а не screw-geodesic; для рига нужны явные `Motor::nlerp`
   и (позже) `Motor::sclerp`/`Rotor` без второго math path (OQ-02). Слои +
   маски + additive; state machine с crossfade; root motion — delta
   extraction (in-place по умолчанию для RPG); сжатие — квантование +
   keyframe reduction на этапе импорта (offline), не в рантайме.
6. **IK/процедурно:** two-bone analytic IK (закон косинусов) — для ног/рук
   в DEMO-003; FABRIK/CCD — только с лимитами углов и итерационным бюджетом;
   look-at/aim — через rotor из `Motor`; spring/secondary — полуявный Euler
   с фиксированным шагом; всё — моторами, без второго math path.
7. **План:** T-062b..g (FBX-семантика) и T-070..T-082 (§7). Минимальный путь
   для DEMO-003 — T-070..T-076 + T-078 + DEMO-003 (idle/walk/attack,
   герой/NPC, диалоги поверх). Анти-«игрушечные»
   критерии: CPU-эталон == GPU (допуск), детерминизм (бит-в-бит при том же
   seed/шаге), ноль аллокаций в кадре (профайлер), типизированные ошибки
   импорта, golden-тесты на фикстурах.

---

## 1. Индустриальные подходы к ригу и скиннингу

### 1.1. Иерархия суставов, локальные/мировые трансформы

Скелет — это дерево (в FBX — DAG через `Connections`, но для рига всегда
дерево; см. §2.1). Каждый joint `j` имеет:

- **parent** `p(j)` (или `None` для root);
- **local transform** `L_j` — относительно parent (в bind pose — rest local);
- **world transform** `W_j` — относительно сцены/корня скелета;
- **bind pose** `B_j` — world transform в bind pose (T-pose / A-pose);
- **inverse bind** `B_j⁻¹` — то, что реально хранится для скиннинга.

Forward kinematics (FK) — аккумуляция по дереву:

```
W_root = L_root
W_j    = W_{p(j)} * L_j          // geometric product моторов
```

В PGA3D `L_j`, `W_j` — это `Motor` (unit even versor, 8 коэффициентов:
scalar + 3 bivector (rotation) + 3 ideal bivector (translation) +
pseudoscalar). Композиция — geometric product, применение к точке —
sandwich `M * P * ~M` (`apply_point`), к направлению — `transform_direction`
(без translation-части). Это ровно то, что уже делает `Motor` в 3Tone:
`Motor` — rotation + translation в одном объекте, без разделения на
quaternion + vector + matrix.

**Почему локальные, а не мировые, в клипах:** локальные позы позволяют
миксовать анимации по частям тела (reload + поворот бёдер), применять
gameplay-коррекции (поворот hips при повороте камеры), делать additive-слои
и retargeting. Мировые позы в клипах — антипаттерн (кроме baked/root motion).

**Порядок joints:** parent всегда раньше child в массиве (топологический
порядок). Это даёт:

- FK одним линейным проходом без рекурсии и без поиска parent;
- `group_size` (размер поддерева, включая себя) для групповых операций
  (например, применить мотор сустава ко всем позициям его поддерева —
  приём из Klein/GA-туториалов);
- кэш-локальность и детерминизм (один и тот же порядок обхода всегда).

```rust
// Псевдокод: SkeletonAsset (immutable, из импорта)
pub struct Joint {
    pub name: String,              // только для импорта/отладки, не в hot path
    pub parent: Option<u16>,       // индекс parent, None = root
    pub rest_local: Motor,         // L_j в rest pose
    pub bind_world: Motor,         // B_j (world в bind pose)
    pub inv_bind: Motor,           // B_j⁻¹ (для скиннинга)
    pub limits: JointLimits,       // см. §1.2
}

pub struct SkeletonAsset {
    pub joints: Vec<Joint>,        // топологический порядок
    pub root: u16,
    pub name: String,
    pub version: u32,
}
```

> **Terminology:** в индустрии говорят «bones», но трансформы действуют на
> joints. В 3Tone везде `Joint` / `Skeleton`, не `Bone` (чтобы не путать
> с mesh-геометрией между joints).

### 1.2. Bind pose / inverse bind / rest pose, joint weights, лимиты влияний

Три понятия, которые нельзя смешивать:

| Понятие | Что это | Где хранится |
|---|---|---|
| **Bind pose** | Поза, в которой художник прилинковал меш к скелету (обычно T-pose). Все `W_j = B_j`. | `Pose (BindPose)` в FBX; `inverseBindMatrices` в glTF |
| **Rest pose** | Нейтральная поза скелета (часто = bind pose, но не всегда: rest может быть A-pose, bind — T-pose). | `rest_local` в `SkeletonAsset` |
| **Inverse bind** | `B_j⁻¹` — переводит вершину из mesh space в joint space. Именно он участвует в формуле скиннинга. | `inv_bind` в `SkeletonAsset` |

Формула скиннинга (LBS, см. §1.3) использует **именно** `B_j⁻¹`, а не
`W_j⁻¹`. Путаница `W_j⁻¹` vs `B_j⁻¹` — самая частая ошибка в самописных
импортёрах: меш «улетает» при первой же позе, отличной от bind.

**Joint weights (влияния):**

- На вершину — список `(joint, weight)`, `Σ w = 1`, `w ≥ 0`.
- **Лимит влияний на вершину:** 4 — стандарт для real-time (glTF
  `JOINTS_0`/`WEIGHTS_0` = vec4; FBX кластеры формально без лимита, но
  движки режут до 4/8 при экспорте). 3Tone: базовый layout 4 влияния на вершину, расширяемый до 8 (JOINTS_1/WEIGHTS_1) (см. §3.3).
  Веса с >4 влияниями при импорте **нормализуются и урезаются** (top-4 по
  весу + перенормализация), с предупреждением в `ImportReport`, а не молча.
- **Лимит суставов в скелете:** базовый 64 (uniform palette с проверкой
  GL_MAX_VERTEX_UNIFORM_VECTORS), расширяемый 128+ (UBO/texture); не
  архитектурный потолок продукта. См. §3.3.
- **Нормализация:** при импорте веса перенормализируются к сумме 1
  (если сумма ≠ 0; если сумма = 0 — вершина rigid к root, `w_root = 1`,
  с предупреждением). При runtime-коррекциях (painting) — то же правило.
- **Smooth falloff:** веса должны плавно спадать по кольцам вершин вокруг
  сустава; резкие скачки = creases/pinching. Это арт-критерий, но импортёр
  должен его не ломать (не квантовать веса грубее, чем 1/255 без нужды).

**Лимиты суставов (joint limits):** min/max углы по осям (или конус для
ball-joint), min/max translation, min/max scale. В FBX — свойства
`...Active` + min/max на `Model`; в glTF — отсутствуют (добавляются
движком). В 3Tone `JointLimits` хранится в `SkeletonAsset`, применяется
в IK/CCD/FABRIK и в процедурных коррекциях, **не** в FK (FK без лимитов —
иначе клипы с «нелегальными» позами ломаются молча).

```rust
pub struct JointLimits {
    pub min_euler: [f32; 3],   // градусы, в joint space (см. §5)
    pub max_euler: [f32; 3],
    pub min_trans: [f32; 3],
    pub max_trans: [f32; 3],
    pub enabled: bool,
}
```

### 1.3. LBS vs DQS (motor-blend): формулы, плюсы/минусы, выражение через PGA3D

#### LBS (linear blend skinning) — стандарт

```
M_ij = W_j * B_j⁻¹                    // skinning matrix сустава j для вершины i
v'   = Σ_j w_ij * (M_ij * v)          // линейная смесь позиций
```

- `M_ij` — аффинная матрица (в движках — `mat4`; в 3Tone CPU-эталоне —
  мотор + scale, см. ниже).
- Плюсы: дёшево, везде поддерживается (FBX `Linear`, glTF, Unity/Unreal/
  Godot), представляет scale/shear, просто на GPU (4× `mat4 * vec4` + mix).
- Минусы: **candy-wrapper** при twist > ~90° (среднее двух повёрнутых
  позиций — внутри окружности: радиус `r·cos(θ/2)`, при 180° — 0, меш
  схлопывается в линию); **volume loss** при сгибах; blended matrix —
  не rigid (содержит scale/shear), поэтому нормали нужно пересчитывать
  отдельно.

#### PGA-DQS / motor-blend — основной rigid-режим персонажей

Dual quaternion skinning (Kavan et al., 2007) и его PGA3D-близнец
motor-blend. В PGA3D `Motor` — unit even versor (8 ненулевых коэффициентов:
scalar + 3 spatial bivector + 3 ideal bivector + pseudoscalar), изоморфный
unit dual quaternion `q = q_r + ε q_d`. **Нельзя путать два разных
алгоритма:**

```
# PGA-LBS (эталон и совместимость): смешиваем ПРЕОБРАЗОВАННЫЕ ТОЧКИ
P'   = Σ_j w_ij · (S_ij · P · ~S_ij)          # S_ij = W_j · B_j⁻¹
n'   = normalize( Σ_j w_ij · transform_direction(S_ij, n) )

# PGA-DQS / motor-blend: смешиваем МОТОРЫ, затем один sandwich
S_ij = W_j · B_j⁻¹                             # unit rigid motor
B    = Σ_j w_ij · (sign_aligned S_ij)          # sign alignment обязателен
M    = normalize_motor(B)                      # проекция на unit-моторы
v'   = M · v · ~M  (= M.apply_point(v))
n'   = normalize(M.transform_direction(n))
```

**Ключевая математическая деталь (OQ-01).** Произвольная линейная сумма
unit-моторов уже не является unit-мотором: в dual-quaternion виде условия
единичности — `||q_r|| = 1` и `⟨q_r, q_d⟩ = 0` (Study condition). Простое
деление всех 8 коэффициентов на норму **не** является DQS-нормализацией;
и `Motor::normalize()` из `ga.rs` (требует `M·~M = scalar`, иначе
`InvalidMotor`) **не подходит** для сырой суммы. Корректный алгоритм:

1. Выбрать опорный мотор: влияние с максимальным весом; при равенстве —
   сустав с минимальным индексом (детерминизм, независимость от порядка).
2. Для каждого влияния выровнять знак: если `⟨R_i, R_ref⟩ < 0` (inner
   product вращательных 4-компонентных частей, либо полного 8-вектора
   мотора) — взять `-S_i`. `M` и `-M` задают одно преобразование, но без
   alignment сумма может схлопнуться в ~0 → NaN.
3. `B = Σ w_i · S_i` (взвешенная сумма коэффициентов; веса заранее
   нормализованы, `w_i ≥ 0`, `Σ w_i = 1`; нулевые веса пропускаются;
   если все нулевые — identity/fallback, без нормализации нуля).
4. Нормализовать вращательную часть: `q_r' = q_r / |q_r|`; при
   `|q_r| <= EPS` — типизированная ошибка/fallback.
5. Спроецировать dual-часть на ортогональность:
   `q_d' = (q_d - q_r' · ⟨q_r', q_d⟩) / |q_r|`.
6. Восстановить unit `Motor` из `q_r', q_d'` (обратное отображение базиса
   PGA3D, задокументировать индексы коэффициентов и покрыть round-trip
   тестами).

Для 2 влияний это даёт nlerp/dual-quaternion blend (rigid, без
candy-wrapper). Для 3–4 влияний результат — нормированная линейная
комбинация (не geodesic по >2 точкам, но это стандартный DQS и он
приемлем). Реализация должна жить в `ga.rs` (например,
`Motor::normalize_unit()` / `Motor::blend(&[(Motor, f32)])` или
`blend_motors`), с проверкой: (a) сравнение с независимой dual-quaternion
реализацией; (b) `M·~M ≈ 1`; (c) `⟨q_r,q_d⟩ ≈ 0`; (d) antipodal-тест
(`M1`, `-M2` дают тот же результат); (e) независимость от порядка входов;
(f) twist 180° на 50/50 сохраняет радиус `r` (в отличие от LBS
`r·cos(θ/2) → 0`); (g) результат finite и не NaN.

**Альтернативы и компромиссы.** LBS обязателен (scale/shear, совместимость
с FBX `SkinningType=Linear` и glTF `JOINTS_0/WEIGHTS_0`, дёшев на GPU).
DQS — основной режим для персонажей (объём, twist-суставы: предплечье,
хвост, шея). DQS не является физически точной деформацией: joint-bulging
и отсутствие scale/shear — известные ограничения; для сложных суставов
позже возможны corrective shapes/posed-space коррекции. Выбор режима —
на уровне `SkinBinding`/меша/сустава, не глобальный флаг движка (OQ-06).

#### Scale/shear в моторах

`Motor` — только rigid (rotation + translation). Если сустав имеет
non-uniform scale (FBX `Lcl Scaling` ≠ 1), motor-blend его **не**
представит. Решения (по приоритету):

1. **Запретить scale в риге** (рекомендация для 3Tone: scale — только
   на root/меше, не на суставах; импортёр предупреждает и «выпекает»
   scale в `bind_world` где возможно).
2. Хранить scale отдельно: `SkinTransform { motor: Motor, scale: Vec3 }`,
   в LBS — полный `mat4`, в motor-blend — scale применяется отдельно
   (аппроксимация, с предупреждением).
3. Полный аффинный путь — только LBS.

На первом этапе: вариант 1 + предупреждение. Это не «игрушечное» ограничение —
так делают большинство real-time ригов (Unreal/Unity тоже не любят
scale на костях).

### 1.4. Morph targets / blend shapes

- **Что это:** наборы дельт вершин (`position_delta`, опционально
  `normal_delta`) + вес `0..1` на каждый target; итоговая позиция —
  `v + Σ weight_k · delta_k`.
- **FBX:** `Deformer (BlendShape)` → `Deformer (BlendShapeChannel)`
  (`DeformPercent`, `FullWeights`) → `Geometry (Shape)` (`Indexes`,
  `Vertices`, `Normals` — sparse дельты по индексам исходного меша).
- **glTF:** `mesh.primitives.targets` + `weights`, анимация через
  channel `path = "weights"`.
- **Порядок с скиннингом:** morph **до** skinning (дельты в bind space,
  потом LBS/motor-blend). Обратный порядок даёт неверные деформации
  при повёрнутых суставах.
- **3Tone:** `MorphAsset` (дельты как `Vec<(u32, [f32;3], [f32;3])>` или
  dense, если targets плотные), веса — часть `Pose` (или отдельный
  `MorphWeights`, preallocated). CPU-эталон обязателен; GPU — либо
  вершинный шейдер с texture fetch дельт, либо CPU-apply на первом этапе
  (см. §7: morph не блокирует DEMO-003, facial/эмоции — позже).
- **Нормали при morph:** `n + Σ weight_k · normal_delta_k`, затем
  skinning-нормаль (§1.5).

### 1.5. Нормали/касательные при скиннинге

**LBS:** нормаль — та же линейная смесь, но только rotation-части:

```
n' = normalize( Σ_j w_ij * (R_ij * n) )   // R_ij = rotation-часть M_ij
```

Использовать полную `M_ij` (со scale/shear) для нормалей — ошибка
(нужен inverse-transpose; для rigid — просто `R_ij`). Для motor-blend:

```
n' = transform_direction(M, n)            // blended motor, без translation
```

**Касательные (tangent):** аналогично нормалям (`T' = transform_direction(M, T)`),
затем ортогонализация `T' -= N'·dot(N',T')`, `normalize`. На первом этапе
(без normal mapping на персонажах) касательные можно не хранить;
при появлении normal maps — по этой формуле, с тестом на ортогонализацию.

**CPU-эталон vs GPU:** обе формулы должны совпадать в пределах допуска
(см. §7 анти-критерии: `1e-4` на нормализованной геометрии). Тест —
фиксированная поза с twist 90°, сравнение CPU/GPU нормалей.

---

## 2. Форматы и импорт: FBX 7.x, glTF 2.0, OBJ

### 2.1. FBX 7.x (бинарный): что читать для скелета и анимаций

#### Бинарный контейнер (кратко, для `fbx.rs`)

- Заголовок: 23 байта magic `Kaydara FBX Binary \x00\x1a\x00` (два пробела
  после `Binary`!) + `u32` версия (7400 = 7.4, 7500 = 7.5, 7700 = 7.7).
  Поддерживаем 7100..=7700.
- Node Record: `endOffset` + `numProperties` + `propertyListLen` +
  `nameLen: u8` + name + properties + children. До 7500 — `u32` поля
  (null-record 13 байт), с 7500 — `u64` поля (null-record 25 байт).
  `endOffset` — абсолютный от начала файла (позволяет скипать ненужные
  поддеревья без парсинга — критично для 202 MB `cat.fbx`).
- Property types: `Y`(i16) `C`(bool) `I`(i32) `F`(f32) `D`(f64) `L`(i64),
  массивы `f/d/l/i/b` (header: count + encoding + compressedLength;
  encoding 1 = zlib/deflate), `S`(string) `R`(raw bytes).
- **R-блобы (embedded media) пропускаем** — для `cat.fbx` это 4 PNG;
  парсер должен скипать их по `endOffset`, не декодируя.
- Футер: 16-байт FileId + magic `0x0102030405` (не валидируем строго).

#### Дерево объектов: Objects + Connections

FBX — это плоский список объектов (`Objects`) + рёбра (`Connections`).
Каждый объект: `(id: i64, "Name::Class", "SubClass")`. Связи:

- `C: "OO", childId, parentId` — object → object (иерархия, mesh → model,
  cluster → limb node, layer → stack и т.д.);
- `C: "OP", childId, parentId, "PropertyName"` — object → property
  (например, `AnimationCurveNode` → `Model."Lcl Translation"`).

Импортёр строит `HashMap<id, Object>` + adjacency, затем обходит от
root (`parentId = 0`). **Никогда не полагаемся на порядок в файле.**

#### Скелет: Model (LimbNode) + NodeAttribute (LimbNode)

```
Objects:
  Model: <id>, "Model::<name>", "LimbNode" {
    Version, Properties70 { ... }, Shading, Culling
  }
  NodeAttribute: <id>, "NodeAttribute::<name>", "LimbNode" {
    Properties70, TypeFlags = "Skelton"   // sic, опечатка в формате
  }
Connections:
  C: "OO", <LimbNodeModel>, <parentModel>          // иерархия
  C: "OO", <NodeAttribute>, <LimbNodeModel>        // атрибут сустава
```

`Properties70` на `Model` (именно здесь живут TRS):

```
P: "Lcl Translation", "Lcl Translation", "", "A", x, y, z
P: "Lcl Rotation",    "Lcl Rotation",    "", "A", x, y, z   // градусы, Euler
P: "Lcl Scaling",     "Lcl Scaling",     "", "A", x, y, z
P: "RotationOrder",   "enum", "", "", 0                       // 0=XYZ,1=XZY,...
P: "RotationPivot", "RotationOffset", "PreRotation", "PostRotation", ...
P: "InheritType", "int", "", "", 0|1|2                          // RrSs/RSrs/Rrs
```

Полная цепочка локальной матрицы FBX (для справки; на первом этапе достаточно
TRS + RotationOrder, остальное — typed reject/предупреждение):

```
L = T · Roff · Rp · Rpre · R(order) · Rpost⁻¹ · Rp⁻¹ · Soff · Sp · S · Sp⁻¹
```

где `R(order)` — Euler в порядке `RotationOrder` (порядок ABC применяет
A первым: `R = R_C · R_B · R_A`). В 3Tone конвертируем `L` в `Motor`
(см. §2.4): rotation-часть → rotor, translation-часть → translator,
scale — отдельно (см. §1.3).

#### Скиннинг: Deformer (Skin) → Deformer (Cluster)

```
Objects:
  Geometry: <id>, "Geometry::<name>", "Mesh" {
    Vertices: [f64], PolygonVertexIndex: [i32],
    LayerElementNormal { MappingInformationType, ReferenceInformationType, Normals },
    LayerElementUV { ... UVs },
    LayerElementMaterial { ... }, Layer { ... }
  }
  Deformer: <id>, "Deformer::<name>", "Skin" {
    Version, Link_DeformAcuracy: f64,   // sic
    SkinningType: "Linear"              // "Linear" | "Rigid" | ...
  }
  Deformer: <id>, "Deformer::<name>", "Cluster" {
    Version, UserData: (S, S),
    Indexes: [i32], Weights: [f64],
    Transform: [f64; 16],               // 4×4, mesh world в bind pose
    TransformLink: [f64; 16],           // 4×4, joint world в bind pose
    TransformAssociateModel: [f64; 16]  // опционально (eADDITIVE mode)
  }
Connections:
  C: "OO", <Geometry>, <Model Mesh>                 // меш принадлежит модели
  C: "OO", <Deformer Skin>, <Geometry>              // skin на геометрии
  C: "OO", <Deformer Cluster>, <Deformer Skin>      // кластер в skin
  C: "OO", <Deformer Cluster>, <Model LimbNode>     // кластер → сустав
```

Семантика (FBX SDK `KFbxCluster`):

- `Transform` — global initial position узла, содержащего link
  (т.е. mesh world в bind pose);
- `TransformLink` — global initial position link node (joint world в bind);
- `TransformAssociateModel` — global initial position associate model
  (только для `eADDITIVE` link mode; в `eNORMALIZE` игнорируется);
- `Indexes`/`Weights` — control points (вершины) и их веса для этого
  сустава; длины массивов равны.

**Вывод для 3Tone (точные пространства):**

`Transform` — глобальный bind-трансформ **mesh/model-узла**, содержащего
геометрию (не обратная `TransformLink` и не «то же самое»); `TransformLink` —
глобальный bind-трансформ сустава (link node); `TransformAssociateModel` —
глобальный bind-трансформ associate model (актуален для `Additive` link
mode). Порядок матриц в FBX — column-major (как в OpenGL), но проверять
по конкретным данным/тестам.

Есть два эквивалентных соглашения; выбрать одно и зафиксировать в
`ImportReport`/тестах:

1. **Mesh-local / actor space (рекомендуется для 3Tone):** вершины остаются
   в bind-local пространстве меша; позы суставов считаются относительно
   mesh/model-корня (актёра); bind-мир сустава в этом пространстве
   `B_j = Transform⁻¹ · TransformLink`; `inv_bind_j = B_j⁻¹ =
   TransformLink⁻¹ · Transform`. Тогда при bind-позе
   `S_j(bind) = W_rest_j · inv_bind_j ≈ I`, где `W_rest_j` — FK по
   LimbNode-иерархии в mesh-local пространстве (должен совпасть с
   `Transform⁻¹ · TransformLink`). Затем renderer применяет actor `Motor`.
2. **Bind-world canonical (удобно для статического импорта):** вершины
   запекаются в канонические bind-world координаты (умножены на
   `Transform` и конверсию осей/единиц); суставы тоже в bind-world;
   `B_j = TransformLink`, `inv_bind_j = TransformLink⁻¹`; `W_j(t)` — в
   bind-world; итог скиннинга уже world, поэтому actor-трансформ не
   применять дважды.

**Корректная проверка bind-позы** (а не `Transform·TransformLink⁻¹ ≈ I`!):
`W_rest_j · inv_bind_j ≈ I` (для всех суставов/кластеров, проверять и
позиции, и ориентацию тестовых точек); плюс сверка FK rest-иерархии с
`TransformLink` и `Pose (BindPose)` — расхождения идут в `ImportReport`.
Если `TransformLink` отсутствует — fallback на `Pose (BindPose)`/rest-FK
с предупреждением, не молчаливый identity.

**`SkinningType`:** `Linear` → LBS; `Rigid` → top-1 влияние; `DualQuaternion`
(редко) → motor-blend; неизвестное значение — типизированная ошибка, не
молчаливый fallback. `LinkMode` (`Normalize`/`TotalOne`/`Additive`):
На первом этапе поддерживается `Normalize`; `TotalOne` — нормализация к 1; `Additive` —
явно отклонять/откладывать (T-062d), не трактовать как `Normalize`.

#### Анимации: AnimationStack → AnimationLayer → AnimationCurveNode → AnimationCurve

```
Objects:
  AnimationStack: <id>, "AnimStack::<take>", "" { Properties70 { ... } }
  AnimationLayer: <id>, "AnimLayer::<name>", "" { }
  AnimationCurveNode: <id>, "AnimationCurveNode::<name>", "" {
    Properties70 { P: "d|X", "Number", "", "A", 0; P: "d|Y", ...; P: "d|Z", ... }
  }
  AnimationCurve: <id>, "AnimationCurve::<axis>", "" {
    Default: f64, KeyVer: 4008,
    KeyTime: [i64], KeyValueFloat: [f32],
    KeyAttrFlags: [i32], KeyAttrDataFloat: [f32], KeyAttrRefCount: [i32]
  }
Connections:
  C: "OO", <AnimationLayer>, <AnimationStack>
  C: "OO", <AnimationCurveNode>, <AnimationLayer>
  C: "OP", <AnimationCurveNode>, <Model>, "Lcl Translation" | "Lcl Rotation" | "Lcl Scaling"
  C: "OP", <AnimationCurve>, <AnimationCurveNode>, "d|X" | "d|Y" | "d|Z"
```

- **Take = AnimationStack.** Один stack = один клип (например,
  `AnimStack::Take 001`). Несколько слоёв (`AnimationLayer`) в одном
  stack — суммируются (base layer обязателен; additive-слои — по
  `KeyAttrFlags` / свойствам слоя, см. §4.3).
- **Кривая = один компонент** (`d|X`/`d|Y`/`d|Z`). Три кривые
  (`X/Y/Z`) образуют один канал (translation/rotation/scaling).
  Ключи трёх осей **не обязаны совпадать по времени** — объединяем
  по union времени (семплируем все оси на общем гриде, недостающие
  оси — `Default`).
- **Время:** `KeyTime` — i64 KTime, `1 сек = 46186158000` тиков.
  Конвертация: `seconds = key_time as f64 / 46186158000.0`. KTime —
  i64-exact, не влезает в f32 (поэтому храним как i64 до конвертации).
  `GlobalSettings/TimeSpanStart`/`TimeSpanStop` — границы take.
- **Интерполяция:** `KeyAttrFlags` кодирует interpolation/weighted/
  tangent для каждого ключа (linear / constant / cubic / weighted).
  На первом этапе: linear → `slerp`/`lerp`, constant → `step`, cubic → hermite
  (см. §4.2); weighted — с предупреждением, аппроксимируем cubic.
- **Rotation:** кривые — Euler-градусы в порядке `RotationOrder` сустава.
  Конвертация в мотор: Euler → rotor (с учётом порядка!) → `Motor`.
  **Continuity fix:** разворачиваем углы так, чтобы соседние ключи
  не прыгали через ±180° (unwrap по осям перед конвертацией).
- **BakeAnimation:** если в файле есть baked-кривые (все суставы на
  каждом кадре) — это идеальный случай для 3Tone (прямые `MotorTrack`);
  если кривые sparse — дополняем rest pose между ключами (см. §4.2).

#### GlobalSettings: единицы, оси, время; Model transforms и RotationOrder

`GlobalSettings/Properties70` содержит `P`-записи. Для `cat.fbx` фактически:
`UpAxis=1` (+Y), `FrontAxis=2` (+Z), `CoordAxis=0` (+X),
`UnitScaleFactor=1.0`, `OriginalUnitScaleFactor=1.0`, `TimeSpanStart=0`,
`TimeSpanStop=46186158000`. Не полагаться на дефолты — читать из файла.

- **Единицы:** FBX по умолчанию в сантиметрах: `1 unit = 1 см` при
  `UnitScaleFactor=1`; `UnitScaleFactor=100` → 1 unit = 1 м. В метры:
  `unit_scale = UnitScaleFactor / 100.0`. **Но** у модели есть собственный
  `Lcl Scaling` (в `cat.fbx` `(100,100,100)`), который умножается на
  геометрию/суставы. Для `cat.fbx`: `100 × (1.0/100) = 1.0` — итог уже в
  метрах; нельзя применять и `Model scale`, и `UnitScaleFactor` дважды.
  Для статического меша без иерархии итоговый масштаб =
  `unit_scale × Model.Lcl Scaling` (по осям); при non-uniform/dет<0 —
  печь в вершины или типизированная ошибка/предупреждение (Motor не
  представляет scale/shear).
- **Оси:** `UpAxis`/`FrontAxis`/`CoordAxis` + `*Sign` (или `Original*`).
  Конвертация в канон 3Tone (RH, +Y up, −Z forward, метры, UV top-left,
  CCW) — один раз на импорте через `MeshImportOptions`/GA; при смене
  рукости — разворот winding (уже есть в `mesh_import.rs`).
- **Время:** `KeyTime` — i64 в KTime, `1 сек = 46186158000` тиков. Держать
  i64 до конвертации в `f64` секунды (f32 теряет точность на длинных
  таймлайнах); `TimeSpanStart/Stop` — границы take.

**Model transforms (FBX evaluation stage).** Анимируемые свойства —
`Lcl Translation` (3 double), `Lcl Rotation` (3 double, градусы Euler),
`Lcl Scaling` (3 double) в `Properties70` (или прямыми дочерними узлами, как
читает текущий `fbx.rs`). Полная цепочка FBX/Maya:

```
L = T · Roff · Rp · Rpre · R(order) · Rpost⁻¹ · Rp⁻¹
      · Soff · Sp · S · Sp⁻¹
```

где `Roff`/`Rp` — RotationOffset/Pivot, `Rpre`/`Rpost` — PreRotation/
PostRotation, `R(order)` — Euler в `RotationOrder`, `Soff`/`Sp` — Scaling
Offset/Pivot, `S` — Scaling; `P` — родительский world. Плюс `InheritType`
(RrSs/RSrs/Rrs) и Geometric Translation/Rotation/Scaling у 3ds Max-файлов.
На первом этапе поддерживаем `T` + `R(order)` + `S` (и документируем это);
`PreRotation`/`PostRotation`/pivots/`InheritType`/Geometric — либо
поддержать в T-062c по мере фикстур, либо явно отклонять типизированной
ошибкой/предупреждением, **не** молча игнорировать. Двухстадийный импорт:
(1) FBX evaluation — восстановить локальные/мировые трансформы с учётом
всех компонент; (2) canonicalization — перевести в `Motor + optional
Scale`; если есть shear/отрицательный determinant/неприводимый scale —
предупреждение/ошибка, не приближать молча.

**RotationOrder (FBX enum):**

| Значение | Порядок |
| --- | --- |
| 0 | XYZ |
| 1 | XZY |
| 2 | YZX |
| 3 | YXZ |
| 4 | ZXY |
| 5 | ZYX |
| 6 | SphericXYZ (отдельно или отклонять) |

Для `XYZ` Autodesk задаёт композицию `R = Rz · Ry · Rx` (в своей
договорённости матриц/векторов); все 6 обычных порядков поддержать и
покрыть golden-тестами на известных углах, `SphericXYZ` — явно отклонять
или реализовать отдельно. Конвертировать Euler → `Rotor`/`Motor` с учётом
порядка; для анимационных кривых Euler по осям — сначала интерполировать
углы (с continuity unwrap ±180°), затем строить ротор (либо bake в
per-joint Motor-треки на импорте).

**Единицы/оси суставов:** к `Lcl Translation` суставов и `Transform`/
`TransformLink` применять тот же `unit_scale` и осевую конверсию, что и к
мешу; скиннинг работает уже в метрах/каноне.#### Pose (BindPose) — контрольный источник

```
Objects:
  Pose: <id>, "Pose::<name>", "BindPose" {
    PoseNode { Node: <modelId>, Matrix: [f64; 16] }  // world в bind pose
  }
```

Используем как **валидацию**: `bind_world` из `PoseNode.Matrix` должен
совпадать с аккумуляцией `L_j` в rest pose (допуск `1e-4`). Расхождение —
предупреждение в `ImportReport`, не ошибка (файлы из разных DCC
расходятся в порядках умножения).

#### Что именно читать из бинарного FBX (чеклист для `fbx.rs`)

| Приоритет | Узлы | Зачем |
|---|---|---|
| P0 (этап 1) | `GlobalSettings` (UnitScaleFactor, оси, TimeSpan) | единицы/оси/время |
| P0 | `Objects/Model (LimbNode)` + `Properties70` (Lcl TRS, RotationOrder) + `Connections OO` | иерархия + rest local |
| P0 | `Objects/Geometry (Mesh)` (Vertices, PolygonVertexIndex, LayerElementNormal/UV) | меш (уже есть) |
| P0 | `Deformer (Skin)` + `Deformer (Cluster)` (Indexes, Weights, Transform, TransformLink) + `Connections` | веса + inv_bind |
| P0 | `AnimationStack`/`AnimationLayer`/`AnimationCurveNode`/`AnimationCurve` (KeyTime, KeyValueFloat, KeyAttrFlags, Default) + `Connections OP` | клипы |
| P1 | `Pose (BindPose)` (PoseNode/Matrix) | валидация bind |
| P1 | `Deformer (BlendShape)`/`BlendShapeChannel`/`Geometry (Shape)` | morph (следующий этап) |
| P2 | `Material`/`Texture`/`Video` (Content) | текстуры (пропускать R-блобы, см. `cat.fbx`) |
| P2 | `Model (Null/Camera/Light)`, `NodeAttribute` | сцена, не риг |

**`cat.fbx` по этому чеклисту:** P0-строки 1–2 (меш) — да; строки 3–5
(скелет/скиннинг/анимации) — **нет** (файл статический). Поэтому
T-062b+ (см. §7) — это работа на **будущих фикстурах**, а не на `cat.fbx`.

### 2.2. glTF 2.0 (для сравнения и как второй источник)

glTF чище FBX (JSON + бинарные буферы, открытая спецификация), поэтому
его удобно использовать как **эталон семантики** и как второй импортёр
(например, для тестовых персонажей DEMO-003, если FBX-фикстур нет).

- **Скелет:** `skins[]`: `{ joints: [nodeIdx], inverseBindMatrices: accessorIdx,
  skeleton: nodeIdx (optional) }`. Joints — это узлы (`nodes[]` с
  `children`), inverse bind — `mat4` на каждый joint (column-major).
- **Веса:** `mesh.primitives.attributes.JOINTS_0` (vec4 индексов) +
  `WEIGHTS_0` (vec4 весов). Все примитивы скинненного меша обязаны
  иметь оба атрибута.
- **Формула:** `jointMatrix[j] = inverse(globalTransform) * globalJointTransform[j] * inverseBindMatrix[j]`,
  `v' = Σ w_ij · jointMatrix[j] · v`. Трансформ узла с `skin`
  **игнорируется** (кроме `skeleton` root) — важное отличие от FBX.
- **Анимации:** `animations[]`: `{ channels: [{ sampler, target: { node, path } }],
  samplers: [{ input (times), output (values), interpolation }] }`,
  `path ∈ {translation, rotation, scale, weights}`,
  `interpolation ∈ {LINEAR, STEP, CUBICSPLINE}` (CUBICSPLINE: output ×3 —
  in-tangent, value, out-tangent). Rotation — quaternion `(x,y,z,w)`.
- **Вывод для 3Tone:** glTF → `SkeletonAsset` + `MotorTrack` тривиально
  (quaternion → rotor → motor). Если DEMO-003 персонажи придут как glTF —
  импортёр glTF может быть даже раньше FBX-скелета (§7; отдельного glTF-импортёра в текущем плане пока нет).
  Но FBX остаётся обязательным (DCC-пайплайн: Maya/Blender → FBX).

### 2.3. OBJ (без скелета)

OBJ: только `v`/`vt`/`vn`/`f`, без иерархии, весов, анимаций. В 3Tone —
только для статических мешей через `mesh_import.rs` (уже есть).
Для персонажей DEMO-003 OBJ **не подходит** (нет скелета) — только
FBX/glTF. Не тратим время на «скелет в OBJ» (его нет в формате).

### 2.4. Как вписать в `fbx.rs` / `mesh_import.rs`

`mesh_import.rs` уже задаёт канон: **RH, +Y up, −Z forward, метры,
UV top-left, CCW**. FBX-импортёр скелета должен конвертировать в этот
канон **один раз, при импорте** (offline), а не в рантайме:

1. **Единицы:** `unit_scale = UnitScaleFactor / 100` (см. §2.1).
   В реальном `cat.fbx` фактически `UnitScaleFactor = 1.0` (1 unit = 1 см)
   и `Model Lcl Scaling = (100,100,100)`; итог `100 × 0.01 = 1.0` — вершины
   уже в метрах (≈1.07 м). Импортёр обязан различать эти два фактора
   (единицы файла × локальный scale модели), читать оба и применять
   ровно один раз (или испечь в вершины при импорте).
2. **Оси:** из `OriginalUpAxis`/`OriginalFrontAxis` + знаки строим
   `Motor` (или `Mat4` на границе) конвертации в канон 3Tone.
   При смене рукости (LH → RH) — **разворот winding** (уже есть в
   `mesh_import.rs`) + зеркалирование UV по необходимости.
3. **TRS → Motor:** `Lcl Translation` (× `unit_scale`) → translator;
   `Lcl Rotation` (Euler, градусы, порядок `RotationOrder`) → rotor;
   `Lcl Scaling` → scale (см. §1.3: предупреждение, если ≠ 1 на суставе).
   `Motor = translator * rotor` (порядок: сначала rotation, потом
   translation — проверить golden-тестом на известном примере).
4. **Веса:** `Indexes`/`Weights` из кластеров → `Vec<(joint, weight)>`
   на вершину, top-4 + перенормализация (§1.2). Индексы FBX —
   control points = вершины меша (не polygon corners).
5. **Время:** `KeyTime / 46186158000.0` → секунды (f32/f64, затем
   квантование в клип, см. §4.6).
6. **Отчёт:** `ImportReport { warnings: Vec<ImportWarning>, stats }` —
   все «молчаливые» fallback (top-4 обрезка, scale на суставе,
   weighted-кривые, BindPose-расхождение) идут сюда, не в `eprintln!`.

**Структура модулей (план, без изменения кода в этом PR):**

```
rust/src/
  fbx.rs            // бинарный парсер (уже есть, mesh-путь)
  fbx_skeleton.rs   // NEW: LimbNode/Cluster/BindPose → SkeletonAsset
  fbx_animation.rs  // NEW: Stack/Layer/CurveNode/Curve → AnimationClip
  mesh_import.rs    // канон осей/единиц/winding (уже есть, расширить)
  skeleton.rs       // NEW: SkeletonAsset, Pose, FK (см. §3)
  skinning.rs       // NEW: CPU-эталон LBS/motor-blend (см. §3)
  animation.rs      // NEW: клипы, слои, state machine (см. §4)
  ik.rs             // NEW: two-bone, FABRIK/CCD, look-at (см. §5)
  ga_animation.rs   // уже есть: MotorTrack/MotorKeyframe/Easing
```

---

## 3. Runtime-архитектура: SkeletonAsset / Pose / Skinning

### 3.1. SkeletonAsset (immutable)

См. §1.1. Дополнительно:

- `version: u32` — версия формата ассета (для `json.rs` сериализации,
  см. §6);
- `joint_count: u16`, `max_influences: u8` (базово 4, расширяемо);
- `rest_pose: Vec<Motor>` — `rest_local` по суставам (для сброса/бленда);
- `bind_world: Vec<Motor>`, `inv_bind: Vec<Motor>` — для скиннинга;
- `limits: Vec<JointLimits>` — для IK/процедурно;
- `name_map: Vec<String>` — только для импорта/отладки, не в hot path.

`SkeletonAsset` создаётся **только** импортёром (FBX/glTF) или
конструктором в тестах. В рантайме не мутируется (кроме загрузки
нового ассета). Сериализация — своим `json.rs` (см. §6), бинарный
формат — по образцу `MeshAsset` v3 (versioned, little-endian, bounded).

### 3.2. Pose (mutable, preallocated, без аллокаций)

```rust
pub struct Pose {
    local: Vec<Motor>,   // L_j на текущий кадр (preallocated, len = joint_count)
    world: Vec<Motor>,   // W_j (preallocated)
    morph_weights: Vec<f32>, // preallocated, len = morph_count (может быть 0)
}

impl Pose {
    pub fn new(skeleton: &SkeletonAsset) -> Self { /* preallocate */ }
    pub fn reset_to_rest(&mut self, skeleton: &SkeletonAsset) { /* copy */ }
    pub fn update_world(&mut self, skeleton: &SkeletonAsset) {
        // Один линейный проход, топологический порядок, без аллокаций:
        for (i, joint) in skeleton.joints.iter().enumerate() {
            self.world[i] = match joint.parent {
                Some(p) => self.world[p] * self.local[i],
                None => self.local[i],
            };
        }
    }
}
```

Правила:

- `Pose` владеет двумя `Vec<Motor>` (local + world), переиспользуется
  каждый кадр. **Ноль аллокаций в кадре** — проверяется профайлером
  (`profile.rs`, см. §6) и тестом с подсчётом аллокаций (если доступен
  в headless) или ревью + `cargo test` на повторное использование.
- `local` — то, что пишут анимация/IK/процедурно; `world` — результат
  FK. Скиннинг читает `world` + `inv_bind`.
- Детерминизм: `update_world` — чистый проход без ветвлений по
  floating-point состоянию; порядок суставов фиксирован (топологический).
- Пауза/скорость/время — см. §4.7 (время живёт в `AnimationPlayer`,
  не в `Pose`).

### 3.3. Skinning: CPU-эталон + GPU bone palette

#### CPU-эталон (обязателен, для headless-тестов)

```rust
pub enum SkinningMode { Lbs, MotorBlend }

pub fn skin_cpu(
    mesh: &MeshAsset,          // позиции/нормали в bind space
    skeleton: &SkeletonAsset,
    pose: &Pose,
    mode: SkinningMode,
    out_positions: &mut [f32], // preallocated
    out_normals: &mut [f32],
) {
    // Для каждой вершины: S_ij = W_j * inv_bind_j (unit rigid motor).
    // PGA-LBS: v' = Σ w * S_ij.apply_point(v); n' = normalize(Σ w * S_ij.transform_direction(n)).
    // PGA-DQS: sign-align(S_ij, ref) → B = Σ w * S_ij; M = normalize_unit(B) // Study condition, см. §1.3
    //          v' = M.apply_point(v); n' = normalize(M.transform_direction(n)).
    // Нельзя вызывать Motor::normalize()/from_multivector() на сырой сумме B!
}
```

CPU-эталон — **источник истины** для тестов: GPU обязан совпадать
с ним в допуске (§7). Headless-тесты гоняют CPU-эталон без GPU.

#### GPU bone palette

- **Базовый путь (первый этап): LBS matrix palette (GLSL 120/330):** `uniform mat4 uBone[N];`
  (в GLSL 120 имя может быть коротким, 64 × 16 floats = 1024 floats = 4 KB;
  драйверы GL 2.1 обычно дают >= 256 vertex uniform vec4, но это
  **аппаратный лимит**). На старте backend запросить
  `GL_MAX_VERTEX_UNIFORM_VECTORS`/`GL_MAX_VERTEX_UNIFORM_COMPONENTS`,
  вычислить доступное число костей с учётом `u_model`/`u_view`/
  `u_projection` и атрибутов (для 4×4: `N = (max_vec4 - reserved)/4`; для
  3×4 — `/3`), и при нехватке — типизированная ошибка/fallback на CPU
  skinning или texture palette (если `MAX_VERTEX_TEXTURE_IMAGE_UNITS > 0`).
  Для >64 суставов — UBO (`GL_UNIFORM_BUFFER`, GL 3.1+/GLSL 330) или
  texture palette; не хардкодить 64 без проверки лимита.
- **Лимиты:** базовые `MAX_JOINTS = 64` (расширяемо UBO/texture), `MAX_INFLUENCES = 4` (расширяемо до 8); импорт режет
  top-4 + перенормирует с записью в `ImportReport`; при >64 суставах —
  типизированная ошибка/предупреждение на импорте или расширение палитры.
- **Что загружаем:** `palette[j] = W_j * inv_bind_j` (моторы считаются на
  CPU; в `mat4` конвертируются только на границе GPU — единственный
  `Motor → Mat4` путь, см. §6). Загрузка — `glUniformMatrix4fv` каждый
  кадр (или UBO `glBufferSubData`).
- **Skinning в model/actor space** (до `u_model`): вершинный шейдер
  скиннит в bind/model space, затем `gl_Position = u_projection * u_view *
  u_model * skinnedPos` — `u_model` применяется **один раз** (actor Motor).
  Это позволяет переиспользовать один скинненный меш с разными `model`.
  Двойной model transform — типичная ошибка, покрыть тестом.

#### Motor/DQ palette (предпочтительный путь для персонажей, T-076)

`Motor` ≅ unit dual quaternion (8 f32), поэтому GPU может принимать
палитру как две `vec4` на сустав (`u_motor_real[N]` + `u_motor_dual[N]`):
это вдвое меньше данных, чем 4×4 `mat4`, и даёт **PGA-DQS** на GPU с той
же математикой, что CPU-эталон:
- CPU на границе упаковывает `Motor` в `(real, dual)` 8 floats по
  задокументированному layout (обратное отображение коэффициентов PGA3D;
  round-trip тест с `Motor`); в ядре `GpuMotorPalette` не живёт —
  только на границе renderer.
- GLSL 120: uniform arrays `vec4 u_motor_real[N]`, `u_motor_dual[N]`
  (N по лимиту `GL_MAX_VERTEX_UNIFORM_VECTORS`: каждый сустав = 2 vec4;
  `N = (max_vec4 - reserved)/2`, с запасом); GLSL 330: UBO
  `layout(std140) uniform MotorPalette { vec4 real[N]; vec4 dual[N]; }`.
- В шейдере: для 4 влияний — sign alignment с опорным (макс. вес),
  взвешенная сумма real/dual, нормализация real, проекция dual на
  ортогональность (`q_d -= q_r * dot(q_r, q_d)` после нормализации),
  затем DQS-преобразование позиции и нормали (кватернионное вращение
  + перенос). Реализация не обязана в точности повторять коэффициенты
  PGA — на границе допустим канонический DQ layout, но layout и знаки
  должны быть зафиксированы и проверены против CPU PGA-DQS (допуск
  `1e-4` на нормализованной геометрии, включая antipodal-кейсы и
  twist 180°).
- CPU fallback обязателен (headless-тесты, драйверы без нужного лимита).

#### GLSL шейдеры (GLSL 120 и 330)

GLSL 120 (совместимость с самым старым GL, как в 3Tone):

```glsl
// vertex, GLSL 120
attribute vec3 aPosition;
attribute vec3 aNormal;
attribute vec4 aJoint;    // vec4 float или vec4 int (см. ниже)
attribute vec4 aWeight;   // vec4, Σ = 1
uniform mat4 uBone[64];
uniform mat4 uMVP;
varying vec3 vNormal;
void main() {
    // LBS: 4 влияния
    mat4 m0 = uBone[int(aJoint.x)];
    mat4 m1 = uBone[int(aJoint.y)];
    mat4 m2 = uBone[int(aJoint.z)];
    mat4 m3 = uBone[int(aJoint.w)];
    vec4 pos = vec4(aPosition, 1.0);
    vec4 skinned = m0 * pos * aWeight.x + m1 * pos * aWeight.y
                 + m2 * pos * aWeight.z + m3 * pos * aWeight.w;
    // Нормали: только rotation-часть (верхние 3×3), затем normalize
    vec3 n = mat3(m0) * aNormal * aWeight.x + mat3(m1) * aNormal * aWeight.y
           + mat3(m2) * aNormal * aWeight.z + mat3(m3) * aNormal * aWeight.w;
    vNormal = normalize(n);
    gl_Position = uMVP * skinned;
}
```

GLSL 330 (core, для новых GL): то же, но `in`/`out`, `layout(location)`,
`#version 330 core`. На первом этапе GPU-путь — LBS matrix palette; motor/DQ palette
(PGA-DQS) — T-076 (см. выше) как предпочтительный путь для персонажей.
CPU-apply + upload готовых позиций — fallback.

**Атрибуты весов:** `aJoint`/`aWeight` — vec4. Индексы — `float`
(GSL 120 без integer attributes в старых GL) или `ubyte`/`ushort`
(GL 3.2+). Веса — `float` (точность) или `ubyte` normalized
(компактность, но квантование 1/255 — только если импортёр так
квантовал, см. §4.6).

### 3.4. Привязка к Renderable / MeshAsset, кэши/буферы

```rust
pub struct SkinnedMesh {
    pub mesh: MeshAsset,        // bind space, с aJoint/aWeight
    pub skeleton: SkeletonAsset,
    pub skinning_mode: SkinningMode,
    pub morph: Option<MorphAsset>,
}

pub struct SkinnedInstance {
    pub skinned: SkinnedMesh,   // shared (Arc / generational handle)
    pub pose: Pose,             // per-instance, preallocated
    pub model: Motor,           // позиция в сцене (model space → world)
    pub gpu_buffers: GpuBuffers, // VBO/VAO handles (generational)
}
```

- `SkinnedMesh` — shared между инстансами (герой + NPC с одним скелетом).
- `SkinnedInstance` — per-instance `Pose` + `model` + GPU handles.
  Generational handles (как в 3Tone `resource.rs`) для GPU буферов —
  stale handle = типизированная ошибка, не use-after-free.
- **Кэши:** `world` в `Pose` — кэш FK; `skinMatrix` на CPU — кэш для
  GPU upload (пересчитывается только если `Pose` dirty — dirty flag
  на `Pose`, сбрасывается после upload). На первом этапе — пересчёт каждый
  кадр (64 сустава × `Motor` product — дёшево), кэш — оптимизация
  позже.
- **Детерминизм:** CPU-эталон детерминирован (фиксированный порядок
  суставов/вершин, без параллелизма в hot path; параллельный DAG
  executor из графа — не для скиннинга). GPU может отличаться
  в последнем бите (fp32) — допуск в тестах, не бит-в-бит.

### 3.5. Тесты (headless, без GPU)

- FK: известная иерархия (3 сустава), известные `L_j` → `W_j`
  (ручной расчёт + golden).
- LBS: 2 сустава, twist 90°/180°, 50/50 — радиус `r·cos(θ/2)` (LBS)
  vs `r` (motor-blend) — analytic oracle (§1.3).
- Sign alignment: противоположные знаки моторов — не NaN (§1.3).
- Нормали: twist 90°, CPU-эталон vs ручной расчёт.
- Импорт: FBX-фикстуры (§7) → `SkeletonAsset` (joint count, inv_bind
  identity-check, веса Σ=1).
- Все тесты — `cargo test`, без GPU, детерминированные.

---

## 4. Анимационные данные и рантайм

### 4.1. Клипы: треки, ключи

Клип = набор треков, каждый трек — один сустав (или morph weight,
или root) + ключи во времени.

```rust
pub enum TrackData {
    Motor(Vec<MotorKeyframe>),       // полный rigid (rotation+translation)
    Rotor(Vec<RotorKeyframe>),       // только rotation (для суставов без translation)
    Translation(Vec<Vec3Keyframe>),  // только translation
    Scale(Vec<Vec3Keyframe>),        // только scale (редко, см. §1.3)
    Scalar(Vec<ScalarKeyframe>),     // morph weights, blend params
}

pub struct Track {
    pub joint: u16,          // индекс сустава (или u16::MAX для root/morph)
    pub data: TrackData,
}

pub struct AnimationClip {
    pub name: String,
    pub duration: f32,       // секунды
    pub tracks: Vec<Track>,
    pub loop_mode: LoopMode, // Once | Loop | PingPong
    pub version: u32,
}
```

- **Уже есть:** `ga_animation.rs`: `MotorTrack`/`MotorKeyframe`/`Easing` —
  это и есть `TrackData::Motor` + детерминированная выборка + `slerp`.
  Расширяем его `Rotor`/`Scalar` треками, не дублируем.
- **Ключи:** `(time: f32, value, interpolation, tangents?)`.
  Время — секунды (после конвертации из KTime/glTF, см. §2).
  Сортировка по времени обязательна (импортёр сортирует + валидирует
  строгое возрастание; дубли — ошибка или merge с предупреждением).

### 4.2. Интерполяция: slerp / nlerp / step / cubic / hermite

Для моторов/роторов:

- **Существующий `Motor::slerp` (3Tone, `ga.rs`):** на самом деле это
  shortest-arc интерполяция вращения через `Quaternion`-совместимость +
  **линейная** интерполяция мирового переноса `M(0)`; это не SE(3)
  screw-geodesic (экспонента винта) и не constant-speed для мотора с
  переносом. `ga_animation.rs` использует его для `MotorTrack`; не менять
  семантику молча — зафиксировать в доках и развивать явными методами
  (OQ-02, T-082).
- **sclerp (SE(3) screw geodesic, позже):**
  ```
  sclerp(a, b, t) = exp(t * log(b * ~a)) * a
  ```
  Для риговых поз локальные вращения и переносы интерполируются раздельно:
  ротор — rotor/Quaternion shortest-arc slerp (в PGA — без второго math
  path, `Rotor`), `Lcl Translation` — линейно/cubic; для blended
  `Motor`-треков — nlerp/DQS-blend. Полный screw-sclerp с `log`/`exp`
  моторов — отдельная задача T-082, если понадобится constant screw
  velocity.
- **nlerp (normalized lerp, DQS-совместимый):**
  ```
  nlerp(a, b, t) = normalize_unit((1−t)·a + t·b)   # Study condition, §1.3
  ```
  Быстрее (без log/exp), не constant-speed; для малых углов (<~30°) разница
  мала. Использовать для blend деревьев, crossfade поз и процедурных
  коррекций; `normalize_unit` — с sign alignment и проекцией dual-части
  (не наивная нормализация и не `Motor::normalize()` на сырой сумме).
- **step:** значение до следующего ключа (для событий, не для поз).
- **cubic / hermite:** для translation/scalar (и для Euler-кривых
  FBX с cubic). Hermite: `p(t) = h00·p0 + h10·m0 + h01·p1 + h11·m1`,
  где `m0`/`m1` — tangents из `KeyAttrDataFloat` (FBX) или
  `CUBICSPLINE` (glTF). Для моторов cubic — **не** напрямую
  (нет tangents в `MotorTrack`); вместо этого — slerp между ключами
  (достаточно на первом этапе; cubic на моторах — позже, через `log`/`exp`
  + hermite в Lie algebra, см. §8).

**Easing** (`ga_animation.rs` уже есть): `Linear`, `Smoothstep`,
`EaseInOut`, `Custom` — применяется к `t` перед slerp/lerp.
Easing — на уровне клипа/слоя, не на уровне ключа (ключи уже
содержат interpolation).

**Выборка (детерминированная):**

```rust
// Псевдокод: sample track at time t (без аллокаций, бинарный поиск)
fn sample_motor(track: &MotorTrack, t: f32, out: &mut Motor) {
    // 1. Найти интервал [k_i, k_{i+1}] (бинарный поиск, t clamp к [0, duration])
    // 2. u = (t - t_i) / (t_{i+1} - t_i), применить easing
    // 3. rotor/translation — slerp/lerp (или nlerp для Motor, см. §4.2) → out
    // 4. Если t вне диапазона — clamp к первому/последнему ключу (или loop, см. §4.7)
}
```

### 4.3. Слои / маски / additive

- **Слои:** base layer (полная поза) + additive слои (дельты).
  Итоговая поза сустава:
  ```
  L_j = base_j * additive_j        // motor product (additive в local space)
  ```
  Additive в **local** space (не world) — иначе повороты parent
  исказят additive. FBX слои → 3Tone слои (base + additive по
  `AnimationLayer`).
- **Маски:** вес слоя на сустав (`0..1`, per-joint или per-bone-group:
  `upper_body`, `lower_body`, `left_arm`, ...). Маска — `Vec<f32>`
  на сустав, preallocated. Blend с маской:
  ```
  L_j = slerp(base_j, additive_j * base_j, mask_j)  // или nlerp
  ```
- **Порядок:** `base → additive (с маской) → procedural (IK/look-at) →
  limits`. Процедурно всегда поверх клипов (см. §5).

### 4.4. Blend trees

Дерево блендов для процедурных поз (например, aim + walk):

```
BlendTree:
  Blend1D(param: speed) → [idle, walk, run]   // 1D blend по скорости
  Blend2D(param: (vx, vz)) → [idle, walk_fwd, walk_back, strafe]  // 2D
  Additive(base, additive, weight)
  MaskedBlend(base, additive, mask)
  Override(base, procedural)                  // IK поверх
```

- Параметры — `HashMap<String, f32>` или типизированный struct
  (`AnimParams { speed: f32, aim: f32, ... }`, preallocated, без
  аллокаций в кадре). Строковые ключи в hot path — **запрещены**
  (только при построении дерева).
- Blend — `slerp`/`nlerp` моторов с весом (см. §4.2). Для >2 входов —
  попарный blend или нормированная смесь (см. §1.3 про >2 влияния).
- Для DEMO-003 достаточно `Blend1D` (speed → idle/walk/run) +
  `Override` (attack поверх). Полные blend trees — production (§7).

### 4.5. State machines / переходы

```rust
pub struct StateMachine {
    pub states: Vec<State>,       // каждый state = клип или blend tree
    pub transitions: Vec<Transition>,
    pub current: usize,
    pub blend_time: f32,          // crossfade длительность
    pub blend_t: f32,             // текущее t crossfade
}

pub struct Transition {
    pub from: usize, pub to: usize,
    pub condition: Condition,     // param > threshold, event, always
    pub duration: f32,            // crossfade
    pub interruptible: bool,
}
```

- **Crossfade:** при переходе — `slerp(prevPose, nextPose, blend_t)`
  на уровне `Pose` (не на уровне клипов). `blend_t` идёт `0→1`
  за `duration` секунд (фиксированный шаг, см. §4.7).
- **Параметры:** `speed`, `is_attacking`, `is_dead`, ... (типизированные,
  preallocated).
- **События/маркеры:** клип может содержать маркеры
  (`{ time: f32, name: String }`, например, `hit` в attack).
  При прохождении маркера — событие в очередь (preallocated ring buffer,
  без аллокаций). События — для урона, звука, частиц в DEMO-003.
- **Детерминизм:** переходы зависят только от параметров и времени
  (фиксированный шаг), не от wall-clock.

### 4.6. Root motion

- **Extraction:** root joint (обычно `hips`/`root`) содержит translation
  в клипе. Delta за кадр:
  ```
  delta = W_root(t)⁻¹ * W_root(t+dt)   // в local space root
  world_delta = model * delta * model⁻¹ // в world space
  ```
- **In-place (по умолчанию для RPG):** root translation **игнорируется**,
  персонаж движется кодом (controller), анимация — только поза.
  Проще, детерминированнее, нет скольжения ног при изменении скорости.
- **Delta (root motion):** персонаж движется по `world_delta`
  (для катсцен, attack-рывков). В DEMO-003: attack — delta (рывок),
  walk — in-place.
- **Скольжение ног (foot sliding):** при in-place walk скорость
  персонажа должна совпадать со скоростью ног в клипе (настраивается
  `root_speed` на клип). Тест: walk-цикл 1 сек, персонаж проходит
  `root_speed` метров — ноги не скользят (визуально + golden на
  позиции root за цикл).

### 4.7. Retargeting (humanoid / socket-маппинг)

- **Humanoid:** маппинг суставов по именам (`hips`, `spine`, `neck`,
  `left_shoulder`, ...) между скелетами с разными именами/иерархией.
  Таблица `RetargetMap { humanoid_joint → skeleton_joint }`.
  Для DEMO-003: герой и NPC — **один** скелет (без retargeting).
  Retargeting — production (когда появятся разные персонажи).
- **Socket-маппинг:** именованные точки на скелете (`hand_r`, `head`,
  `weapon`, ...) для привязки оружия/эффектов/камеры.
  `Socket { joint: u16, local: Motor }` → world = `W_joint * local`.
  Для DEMO-003: `hand_r` (оружие), `head` (диалоговая камера/имя) —
  обязательно (см. §7).

### 4.8. Сжатие: квантование, keyframe reduction, кривые

Всё сжатие — **offline, при импорте**, не в рантайме (рантайм — только
выборка, см. §4.2):

- **Квантование:** моторы → `i16`/`u8` (компоненты `−1..1` → int,
  translation → `f16` или `i16` с масштабом). Декомпрессия — при загрузке
  ассета (один раз), не в кадре. Допуск: поза после квантования
  отличается от исходной < `1e-3` (угол) / < `1e-4` м (translation).
- **Keyframe reduction:** удаление ключей, не влияющих на позу
  в допуске (Douglas-Peucker на кривых, или проверка
  `slerp(k_i, k_{i+2}, 0.5) ≈ k_{i+1}`). Типично −30..−60% ключей
  без визуальной разницы.
- **Кривые:** FBX sparse-кривые → dense `MotorTrack` (семплирование
  на фиксированный шаг, например 30 Hz) или сохранение sparse
  (бинарный поиск, см. §4.2). На первом этапе — sparse (меньше данных,
  точные ключи); dense — если профайлер покажет, что бинарный поиск
  дорог (маловероятно при <100 ключей/трек).
- **Формат ассета:** versioned binary (как `MeshAsset` v3) + `json.rs`
  для метаданных (имена, маркеры). Не JSON для ключей (размер).

### 4.9. Детерминизм и время

- **Fixed step:** анимация тикает фиксированным шагом (например,
  `dt = 1/60`), не переменным frame time. Переменный frame time —
  только для рендера (интерполяция между тиками, если нужна).
  Детерминизм: при том же seed и том же числе тиков — та же поза
  (бит-в-бит на CPU).
- **Пауза:** `time_scale = 0` — поза не меняется, маркеры не
  срабатывают. Пауза — не `dt = 0` в рендере (рендер продолжает).
- **Скорость:** `time_scale` (0.5 = slow-mo, 2.0 = fast-forward) —
  умножается на `dt` перед продвижением времени клипов.
  `AnimationPlayer { time: f32, speed: f32, paused: bool }`.
- **Loop:** `Loop` — `time %= duration` (с учётом маркеров: маркеры
  на границе срабатывают один раз); `Once` — clamp + событие `finished`;
  `PingPong` — туда-обратно.
- **Время в клипах:** секунды (f32). KTime/glTF-время конвертируется
  при импорте (§2). f32 достаточно для клипов < 10 мин
  (точность ~1e-4 сек при 1000 сек — приемлемо; для длинных катсцен —
  f64 время + f32 поза, см. §8).

---

## 5. Процедурная анимация и IK

Всё — моторами (`Motor`, `Rotor`), без второго math path.
Процедурно применяется **поверх** клипов (§4.3 порядок).

### 5.1. Two-bone analytic IK (для ног/рук в DEMO-003)

Для цепочки `root → mid → end` с длинами `L1`, `L2`, цель `target`
(world), pole-вектор `pole` (направление «колена/локтя»):

```
d = clamp(|target - root|, |L1-L2|+ε, L1+L2-ε)
cos_mid = (L1² + L2² - d²) / (2·L1·L2)          // угол в mid (закон косинусов)
mid_angle = acos(clamp(cos_mid, -1, 1))
cos_root = (L1² + d² - L2²) / (2·L1·d)
root_angle = acos(clamp(cos_root, -1, 1))

// Направление root→target:
dir = normalize(target - root)
// Pole: проецируем pole на плоскость, перпендикулярную dir:
pole_dir = normalize(pole - dir * dot(pole, dir))
// mid позиция:
mid_pos = root + dir * L1 * cos(root_angle) + pole_dir * L1 * sin(root_angle)
// end позиция (должна совпасть с target при d в пределах):
end_pos = mid_pos + normalize(target - mid_pos) * L2

// Моторы суставов: rotor из (from_dir, to_dir) через Motor::rotation_between
R_root = rotor_between(bone_dir_root_rest, dir)   // в parent space
R_mid  = rotor_between(bone_dir_mid_rest, normalize(end_pos - mid_pos))
```

- **Pole-вектор** задаёт плоскость сгиба (колено вперёд, локоть назад).
  Без pole — IK неоднозначен (бесконечно решений на окружности).
- **Clamp `d`** — цель за пределами досягаемости → нога/рука
  вытягивается к цели (не NaN). Тест: цель в 2× от длины — поза
  вытянута, не паника.
- **Применение:** `R_root`/`R_mid` — как additive-коррекции к `local`
  (см. §4.3), с весом (blend 0..1 для плавного включения).

### 5.2. FABRIK / CCD (с ограничениями углов)

- **FABRIK:** итеративно двигает joints от end к root и обратно,
  чтобы end совпал с target, сохраняя длины костей. Простой,
  стабильный, но **игнорирует лимиты углов** (может вывернуть сустав).
  Для 3Tone: только с пост-обработкой лимитов (§1.2) и бюджетом
  итераций (например, 10) + tolerance (1e-4 м). Детерминирован
  (фиксированные итерации, без early-out по wall-clock).
- **CCD:** итеративно поворачивает каждый сустав к цели
  (rotor из current_dir → target_dir, clamp лимитами). Учитывает
  лимиты естественно, но медленнее и может «застревать».
  Для 3Tone: CCD для рук/щупалец с лимитами, FABRIK для ног
  без лимитов (или two-bone, см. §5.1 — предпочтительнее).
- **Оба:** только для коротких цепочек (≤ 8 суставов), только
  в `Pose` (не в `SkeletonAsset`), с dirty-флагом (пересчёт только
  если target изменился).

```rust
// Псевдокод: CCD с лимитами (моторы)
fn solve_ccd(pose: &mut Pose, skeleton: &SkeletonAsset, chain: &[u16], target: Point, iters: usize) {
    for _ in 0..iters {
        for &j in chain.iter().rev() {
            let joint_pos = pose.world[j].apply_point(Point::ORIGIN);
            let end_pos = pose.world[*chain.last().unwrap()].apply_point(Point::ORIGIN);
            let to_target = target - joint_pos;
            let to_end = end_pos - joint_pos;
            if to_target.len2() < 1e-8 || to_end.len2() < 1e-8 { continue; }
            let r = Motor::rotation_between(to_end.normalized(), to_target.normalized());
            // clamp r лимитами сустава j (см. §1.2), затем:
            pose.local[j] = pose.local[j] * r;  // additive в local space
            pose.update_world(skeleton);        // или инкрементально
        }
        if (end_pos - target).len() < 1e-4 { break; }
    }
}
```

### 5.3. Look-at / aim

Для головы/глаз/оружия: повернуть сустав так, чтобы его `-Z` (forward)
смотрел на target.

```
forward = transform_direction(W_joint, Vec3::NEG_Z)  // текущий forward
desired = normalize(target - joint_pos)
R = rotor_between(forward, desired)                   // в world space
// Перевести в local space сустава:
R_local = W_parent⁻¹ * R * W_joint⁻¹  // или: local = parent_world⁻¹ * desired_world
// Clamp лимитами (например, только yaw ±60°, pitch ±30° для головы)
```

- **Clamp обязателен** (иначе голова вывернется на 180°).
  Для головы — yaw/pitch лимиты (§1.2).
- **Blend:** look-at с весом (0 = клип, 1 = полный aim) для плавности.
- **Up-вектор:** для полного look-at (с roll) — через `Motor::look_at`
  (rotor + up). На первом этапе — только yaw/pitch (без roll).

### 5.4. Spring / secondary motion

Для волос, плаща, хвоста, оружия (secondary motion поверх клипов):

- **Модель:** verlet-интеграция точек цепочки (или spring на угол
  сустава). Полуявный Euler с фиксированным шагом (§4.9):
  ```
  vel += (target - pos) * stiffness * dt - vel * damping * dt
  pos += vel * dt
  ```
- **На моторах:** spring на угол — `angle += (target_angle - angle) * k * dt`,
  затем `rotor(axis, angle)` как additive. Для цепочки — verlet
  на позициях + `rotor_between` для суставов (как в CCD).
- **Детерминизм:** фиксированный `dt`, фиксированный порядок
  (без параллелизма). Пауза — `dt = 0` (§4.9).
- **Стабильность:** `stiffness`/`damping` с clamp (иначе взрыв
  при большом `dt`). Тест: 1000 тиков, поза не NaN, не улетает.

### 5.5. Blend с keyframe

Процедурно + клип — через additive/override (§4.3):

```
L_j_final = L_j_clip * L_j_procedural   // additive (малые коррекции)
L_j_final = slerp(L_j_clip, L_j_procedural, weight)  // override (IK/aim)
```

- IK/aim — override с весом (плавное включение);
- spring/secondary — additive (малые дельты поверх клипа);
- look-at — override с весом + лимиты (§5.3).

---

## 6. Ограничения 3Tone

Эти ограничения — **не пожелания**, а инварианты движка. Любой
T-задача (§7), нарушающая их, возвращается на доработку.

| Ограничение | Что значит для анимации/рига |
|---|---|
| **Zero third-party dependencies** (только `std`) | Никаких `nalgebra`, `glam`, `serde`, `assimp`, `fbx` крейтов. FBX/glTF парсеры — свои (`fbx.rs`, будущий `gltf.rs`). JSON — свой `json.rs`. Математика — только `Pga3d`/`Motor`. |
| **MSRV 1.70, edition 2021** | Никаких `let-else` вне 1.70? (проверить), `std::sync::OnceLock` (1.70 — да), `f32::clamp` (1.50 — да). Без `#[derive]` макросов из внешних крейтов. `cargo +1.70.0 check` — обязательный гейт (§7). |
| **`unsafe` только в `platform_*.rs`** | Анимация/риг/скиннинг — 100% safe Rust. GPU upload — через существующие `platform_gl.rs`/`render.rs` контракты, без нового `unsafe`. |
| **Real-time safe** (без аллокаций/локов/паник в кадре) | `Pose`, `AnimationPlayer`, `StateMachine`, скиннинг — preallocated, без `Vec::push`/`HashMap`/`Box`/`format!` в кадре. Ошибки в кадре — не `panic!`/`unwrap`, а типизированные `Result` на границе (загрузка ассета) или clamp/ignore в hot path (IK вне досягаемости). Профайлер `profile.rs` — гейт (§7). |
| **Типизированные ошибки** (`Display` + `Error`) | `ImportError`, `SkeletonError`, `AnimationError` — enum с вариантами (`UnsupportedVersion`, `MissingCluster`, `InvalidWeights`, ...), не `String`/`Box<dyn Error>`. Импортёр возвращает `Result<_, ImportError>`, не паникует на битом файле. |
| **JSON-сериализация своим `json.rs`** | `SkeletonAsset`/`AnimationClip` метаданные (имена, маркеры, параметры) — через `json.rs` (строгий RFC 8259, без `serde`). Бинарные ключи/веса — versioned binary (как `MeshAsset` v3), не JSON. |
| **GA как единый мат. аппарат** | Никакого второго `Quaternion`/`Matrix4` math path в ядре. `Motor` — единственный rigid transform. `Mat4` — только на границе GPU (`Motor → Mat4` в `render.rs`/`platform_gl.rs`) и в импортёре (FBX `Transform`/`TransformLink` — `mat4` → `Motor` при импорте). Тест: `grep -r "Quaternion" rust/src/` в ядре — только на границе. |
| **Тестируемость headless без GPU** | Все тесты (§3.5, §4, §5) — `cargo test`, без окна/GPU. CPU-эталон скиннинга — источник истины. `headless-smoke`/`headless-profile` — гейты CI. |

**Дополнительные инварианты (из контекста 3Tone):**

- **Детерминизм:** при том же seed/шаге/входе — та же поза (CPU).
  Никакого `HashMap` с рандомизированным порядком итерации в hot path
  (или сортировка ключей). Никакого wall-clock в анимации (§4.9).
- **Версионирование ассетов:** `SkeletonAsset`/`AnimationClip` —
  `version: u32`, старые версии — явная ошибка (`UnsupportedVersion`),
  не молчаливый fallback (как `MeshAsset` v1 → reject).
- **Bounded:** все `Vec` из файлов — с лимитами (max joints, max keys,
  max file size) + типизированная ошибка при превышении (не OOM-паника
  на 202 MB `cat.fbx`).

---

## 7. Поэтапный план production-grade инкрементов и DEMO-003

Обозначения объёма: **S** — небольшой инкремент, **M** — средний,
**L** — крупный, **XL** — подсистема с несколькими итерациями. Оценки в
днях не используются (владелец планирует по фактическим длительностям).

### 7.1. Импорт FBX: T-062b..T-062g (сначала извлечение данных, затем runtime)

| ID | Задача | Зависимости | Объём | Критерии приёмки | Анти-«игрушечные» (вернуть) |
|---|---|---|---|---|---|
| **T-062b** | Материалы/встроенные текстуры `cat.fbx`: `Material`/`Texture`/`Video`/`Content` → `TextureAsset`/`MaterialDesc` (base color/normal/roughness/metallic), без лишних копий R-блобов; бинарный API только на границе | T-062a, T-058a | M | `cat.fbx` → 1 материал + 4 текстуры/PNG декодируются (с лимитами/стримингом; 8192² не OOM), связи по `Connections` (`OO`/`OP`), диагностика/ошибки | Имена `Video` хардкодом, копирование 85 МБ R-блобов несколько раз, паника/OOM на реальном файле |
| **T-062c** | FBX Model hierarchy + `GlobalSettings` + Model transforms: IDs/имена/родители `Model(LimbNode/Null)`, `Lcl T/R/S`, `RotationOrder` (6 порядков), `Properties70` vs прямые узлы, `UnitScaleFactor`/`Original*`/`UpAxis`/`FrontAxis`/`CoordAxis` (+Sign), `TimeSpan*`; два стадии (FBX eval → canonicalization); `PreRotation`/`PostRotation`/pivots/`InheritType`/`Geometric*` — поддержать или типизированно отклонять/предупреждать | T-062a, T-061 | L | Синтетические фикстуры: иерархия 3+ уровней, все 6 RotationOrder (golden), единицы/оси (cat: `LclScaling=100`, `UnitScaleFactor=1.0` → итог 1.0), `Transform`/`TransformLink` семантика; циклы/битые ссылки → ошибка | Фиксированный XYZ, молчаливое игнорирование PreRotation/pivots/scale, путаница `UnitScaleFactor` и `Lcl Scaling`, «bone» только по имени |
| **T-062d** | FBX Deformer/Skin/Cluster: `Skin` (owning Geometry, `SkinningType`, `Link_DeformAcuracy`), `Cluster` (`Indexes`/`Weights`/`Transform`/`TransformLink`/`TransformAssociateModel`, `LinkMode`, связь с LimbNode), **маппинг control points → выходные вершины** (UV/split vertices наследуют веса своей CP), top-4 + перенормировка, `ImportReport`, `SkeletonAsset`-совместимые данные/сериализация; `cat.fbx` без Skin — явный `MissingSkin`/static | T-062c | L | Синтетическая фикстура с 2–3 суставами/весами (в т.ч. UV-шов: одна CP → несколько выходных вершин с одинаковыми весами); веса Σ=1, индексы валидны; `TransformLink^-1 * Transform` (mesh-local) даёт `W_rest * inv_bind ≈ I`; Additive — типизированная ошибка/отложено; битый файл без паник | Веса по polygon vertex вместо control point, потеря весов при triangulation/UV-разрезах, `Transform·TransformLink⁻¹` как identity-check, молчаливый fallback/DualQuaternion-ошибка |
| **T-062e** | FBX Animation: `AnimationStack/Layer/CurveNode/Curve` (KTime i64 → f64 сек, `KeyValueFloat`, `KeyAttrFlags`/`KeyAttrDataFloat`, `Default`), `OP`-связи на `Lcl Translation/Rotation/Scaling`, Euler per `RotationOrder` + continuity unwrap, объединение sparse-кривых по времени, Loop/Once, маркеры/события если есть | T-062c, T-073 (или параллельно с контрактом клипа) | L | Фикстура: длительность `TimeSpanStop-Start` (1e-4), ключи отсортированы, X/Y/Z union, Euler→rotor golden на всех 6 порядках, cubic/step/linear флаги (неподдержанное — предупреждение/ошибка); KTime не теряется во f32 | Фиксированный XYZ, KTime во f32, прыжки ±180° без unwrap, потеря tangent-флагов молча, `eprintln!` вместо `ImportReport`/ошибок |
| **T-062f** | FBX BlendShape/Morph (`Deformer BlendShape/BlendShapeChannel`, `Geometry Shape`: `Indexes/Vertices/Normals`, `DeformPercent`, `FullWeights`), morph до skinning | T-062d, T-078-контракт | M | Sparse/dense targets, два независимых морфа, нормали нормируются, индексация не меняется, веса clamp 0..1 | Morph после skinning, паника на несовпадении длин, потеря индексов |
| **T-062g** | FBX importer memory/perf profiling на `cat.fbx` (382k CP / 1.47M polygon vertex / 202 MB): замеры пика, отсутствие избыточных копий геометрии, `try_reserve`, единый CP→vertex remap, разумное время | T-062a..T-062e | S | Профиль/замеры, повторный импорт без утечек, цели по памяти/времени зафиксированы в отчёте | Копирование огромных массивов на каждом этапе, OOM/паника на больших counts |

**Правило:** ни одна задача скелета/анимации не считается done без
golden-тестов на синтетических фикстурах (2–3 сустава, twist-цилиндр,
UV-шов, antipodal-моторы, 3–4 влияния); «работает на моём файле» — не
критерий. `cat.fbx` — регрессия mesh/material-пути, не скелета.

### 7.2. Runtime-анимация: T-070..T-081

| ID | Задача | Зависимости | Объём | Критерии приёмки | Анти-«игрушечные» (вернуть) |
|---|---|---|---|---|---|
| **T-070** | ADR-014 + математический контракт (этот документ + `docs/ADR/ADR-014-animation-rig-pga.md`): пространства, rest/bind/inverse bind, LBS vs DQS, нормализация моторов, scale, CPU/GPU layout, ошибки; **новые методы `ga.rs`**: `Motor` blend/normalize_unit (DQS) + `nlerp` (и решение по `sclerp`/семантике существующего `slerp`), без второго math path | — | M | Формулы/контракт зафиксированы; unit-тесты `ga.rs`: DQS-нормализация == dual-quaternion oracle, Study condition `⟨q_r,q_d⟩≈0`, `M·~M≈1`, antipodal/sign, независимость от порядка, endpoints, degenerate/NaN → типизированная ошибка | Наивное «нормализовать 8 коэффициентов», вызов `Motor::normalize()` на сырой смеси, `Quaternion`/`Matrix4` в ядре, недетерминированный порядок |
| **T-071** | `skeleton.rs`: `SkeletonAsset` (immutable: joints в topological order, parent `Option<u16>`, rest_local/bind_world/inv_bind `Motor`, names/ids, deform/socket flags, `JointLimits`, version, лимиты MAX_JOINTS), `Pose` (preallocated local+world+morph_weights, `reset_to_rest`, `update_world` FK = geometric product, dirty flag), сериализация метаданных через `json.rs`/версия, валидация индексов/циклов/NaN | T-070 | M | FK 3-уровневой иерархии == ручной расчёт (1e-6); `Pose` без аллокаций при повторном использовании; битый скелет (цикл/родитель-вперёд/индекс) → ошибка; головые тесты | `HashMap`/String-поиск в кадре, мутабельный runtime state в `SkeletonAsset`, рекурсия/аллокации в FK, невалидированные индексы |
| **T-072** | `skinning.rs`: CPU-эталон `PGA-LBS` + `PGA-DQS` (top-4 влияния, нормали, касательные, zero-weight fallback, `SkinningMode`, preallocated выравнивание/палитра, `SkinnedMesh`/`SkinBinding`) | T-071 | M | Analytic oracle: twist 90°/180° 50/50 — LBS радиус `r·cos(θ/2)` (0.707/0), DQS ≈ `r`; elbow volume; нормали `normalize`; zero weight → identity; 4 влияния; CPU детерминизм бит-в-бит; 0 аллокаций в кадре; `MeshAsset` вершины с весами/JOINTS | Смешивание матриц в ядре, LBS как смесь моторов, DQS без sign alignment/Study projection, нормали полной матрицей, паника на нулевых весах |
| **T-073** | `animation.rs` (или расширение `ga_animation.rs`): `AnimationClip` (duration, tracks ротор/мотор/транслейт/scale/morph, events/markers), `Track`/`Key`, интерполяция step/linear/slerp/nlerp/cubic (при поддержке), loop modes (`Once/Clamp/Loop/PingPong`), `AnimationPlayer` (time в тиках/сек, speed, pause, fixed step), cursor cache без бинарного поиска каждый кадр; без аллокаций в sample | T-070/T-071 | M | Key sampling golden (включая границы/назад/большие скачки/loop wrap), slerp constant-speed тест, детерминизм 1000 тиков, 0 аллокаций, `MotorTrack` существующий API не ломается | Линейная интерполяция роторных коэффициентов, wall-clock, `HashMap` в hot path, `Vec::push` в sample, потеря событий на wrap |
| **T-074** | GPU LBS palette (GLSL 120/330): vertex attributes `a_joints`/`a_weights` + `MeshAsset` skin data; palette upload `u_bone[N]`; capacity discovery `GL_MAX_VERTEX_UNIFORM_VECTORS`; model-space skinning (`u_model` один раз); `Renderer`/`DrawCommand` интеграция; CPU fallback | T-072 | M | CPU LBS == GPU LBS (допуск 1e-4 на фиксированной позе), native-render-check зелёный, несколько инстансов с разными позами, нет двойного model transform, лимит костей проверяется/ошибка | Хардкод 64 без проверки лимита, обязательный UBO для GLSL 120, skinning в world space + повторный `u_model`, неверные нормали/касательные, отсутствие CPU fallback |
| **T-075** | `AnimationController` / state machine / слои: states/transitions по параметрам (bool/float/trigger), crossfade (slerp/nlerp поз), blend 1D, маски/аддитивные слои, events ring buffer (fixed size), root motion extraction (in-place/delta), sockets (`hand_r`, `head`), pause | T-073 | L | Idle↔Walk↔Attack (2 состояния + crossfade 0.2с: середина = смесь, прерывание перехода); trigger живёт один кадр; событие `hit`/`footstep` один раз за цикл/loop; root delta за цикл == `root_speed`; socket world == `W_joint * local`; 0 аллокаций при смене состояния | Анимация «скачком» без crossfade, события через Vec push в кадре, root motion дважды, поиск суставов по строке в кадре |
| **T-076** | GPU motor/DQ palette (PGA-DQS): CPU упаковка `Motor` → real/dual vec4 (layout + round-trip), GLSL 120 uniform arrays/GLSL 330 UBO, sign alignment, real-нормализация, Study projection dual, DQS позиция/нормаль, CPU/GPU parity | T-072, T-074 | L | CPU DQS == GPU DQS (1e-4) на 1/2/4 влияниях, antipodal кейсы, twist 180° без candy-wrapper, 128 суставов через UBO без паники, fallback на CPU при нехватке uniform | DQS только CPU без GPU-пути, shader без Study condition, порядок влияний влияет на результат, layout без round-trip теста |
| **T-077** | Morph targets (CPU + GPU): `MorphAsset` sparse/dense, веса в `Pose`, morph **до** skinning, нормали, 2+ морфа, animated weights track | T-072, T-073 | M | Golden: повёрнутый сустав + morph — дельта в bind space; нормали нормируются; индексация не меняется; 0 аллокаций | Morph после skinning, повторное накопление смещений, паника на несовпадении длин |
| **T-078** | IK/процедурно на PGA3D: two-bone analytic IK (закон косинусов, pole vector, soft IK), joint limits (swing-twist), look-at/aim с clamp, spring/secondary motion (fixed-step damping), override/blend с keyframe (порядок применения) | T-071, T-073 | XL | Достижимая цель — ошибка <1 мм, недостижимая — вытянутая цепь без NaN; сустав не выходит за min/max; look-at clamp (голова не выворачивается); spring 1000 тиков стабилен; IK не ломает keyframe-позу; фиксированные итерации | Two-bone без pole (неоднозначность), IK без clamp/лимитов, spring с переменным dt, IK поверх в world space без учёта базы |
| **T-079** | FABRIK/CCD с лимитами (хвосты/цепи/пальцы), итерационный бюджет, детерминированный early-out по итерациям/допуску (не wall-clock) | T-078 | M | CCD с лимитами — сустав не выходит за min/max; FABRIK 10 итераций — конец == цель (1e-3); бюджет итераций детерминирован | Недетерминированный early-out, FABRIK без лимитов на суставах с лимитами |
| **T-080** | Retargeting (socket/имя-маппинг, локальные роторы + масштаб трансляций по длине конечности) + сжатие (offline квантование роторов smallest-three, keyframe reduction, версионированный формат клипа) | T-073, T-075 | L | Два скелета с разной пропорцией/именами → поза совпадает (1e-3) на маппинге; размер клипа −30..40% при ошибке угла <1e-3; декодирование детерминировано, ренормализация после интерполяции | Retargeting по порядку суставов, сжатие в рантайме, потеря точности хуже заявленного допуска, LOD/JSON для миллионов ключей |
| **T-081** | Production hardening: profiler-гейты 0 аллокаций/локов/паник в кадре, memory budgets, stress (100+ NPC/инстансов), LOD/crowd scheduling (после базовой GPU skinning), resource lifecycle (GPU buffers), сериализация/версии, CI-гейты (fmt/clippy/test/MSRV 1.70) | T-070..T-080 | L | `headless-profile` — 0 аллокаций в Pose/Player/Skinning за 1000 кадров; бюджеты frame time; ресурсы освобождаются/восстанавливаются; стресс без роста памяти; все гейты на чистом чекауте | Аллокации/локи в кадре, утечки GPU/буферов, включение функций в обход профайлера |
| **T-082** | `ga_animation.rs` эволюция (OQ-02): явные `Motor::nlerp`/`sclerp`/`Rotor` slerp без Quaternion path (или документированная граница), совместимость `MotorTrack`, обновление `ga_animation` тестов; `Motor` blending API интегрирован в `ga_field`/узлы при необходимости | T-070 | M | Существующие 23 теста `ga_animation` зелёные; новые тесты screw/constant-speed/antipodal; `Quaternion` в ядре только на явно документированной границе; нет регрессий `ga.rs` | Изменение семантики `Motor::slerp` без документации/тестов, дублирование math path, `unwrap`/NaN |

### 7.3. Минимально достаточный путь для DEMO-003 (изометрическая RPG)

DEMO-003: герой + 2–3 NPC, изометрия, диалоги, звук, динамический свет,
частицы. Анимации: **idle / walk / attack** (+ hit/death позже).
Blend trees 2D, retargeting, FABRIK, morph — не нужны для первого среза.

**Минимальный набор:** T-070 (ADR/математика + `ga.rs` blend/nlerp) → T-071
(`SkeletonAsset`/`Pose`) → T-072 (CPU LBS+DQS) → T-073 (клипы/player) →
T-074 (GPU LBS) → T-075 (state machine/crossfade/events/sockets) →
T-076 (GPU DQS — предпочтительно для персонажей) → T-078 (two-bone +
look-at) → T-062c..e (если есть FBX-риг с анимацией; иначе синтетический/
процедурный риг + клипы в JSON/бинарном формате). Плюс T-060 (звук в
демо), T-063 (частицы), T-064 (динамический свет), T-065 (диалоги),
T-066 (изометрия/мир/персонажи).

**Что нужно от ассетов:**
- один скелет (герой и NPC — один `SkeletonAsset`, разные меши/материалы);
- клипы `idle` (loop), `walk` (loop, `root_speed` для in-place), `attack`
  (once, маркер `hit` + delta-рывок);
- 4 влияния, skinning: CPU LBS/DQS эталон; GPU DQS (или LBS на первом шаге);
- sockets: `hand_r` (оружие/эффект удара), `head` (имя/диалог/look-at);
- диалоги — UI + пауза `AnimationPlayer` + look-at головы (T-065/T-066);
- `cat.fbx` — статический T-pose персонаж-кот (1 материал, 4 PBR-текстуры);
  может быть героем/НПС с процедурными/синтетическими клипами (rig
  добавлен в T-062d/фикстурах), но не источником скелета.

**Чеклист приёмки DEMO-003 (анимационная часть):**
- [ ] idle/walk/attack переключаются по `speed`/`is_attacking` с crossfade
      0.2с (без рывков), переход прерывается.
- [ ] Walk in-place: персонаж проходит `root_speed` за цикл, ноги не
      скользят (golden).
- [ ] Attack: маркер `hit` → урон/звук/частицы один раз; рывок — delta.
- [ ] Look-at головы с clamp, ноги на неровностях (two-bone, pole) —
      без NaN/вытягивания.
- [ ] CPU LBS/DQS == GPU (1e-4), детерминизм 1000 тиков, 0 аллокаций в
      кадре; все тесты headless; MSRV 1.70, clippy/fmt зелёные.

**Анти-«игрушечные» для DEMO-003:** скачки без crossfade; walk скользит;
attack без события (урон «по таймеру»); look-at без clamp выворачивает
голову; паника/`unwrap` на битом ассете или вне досягаемости IK;
`Quaternion`/`Matrix4` math в ядре.

### 7.4. Что извлечь из реального `cat.fbx` (T-062b+) и будущие фикстуры

**`cat.fbx` (факт, проверено):** статический меш без `Deformer`/`Skin`/
`Cluster`/`LimbNode`/`AnimationStack`; `Model Lcl Scaling=(100,100,100)`,
`GlobalSettings UnitScaleFactor=1.0` → итог 1.0 (метры); `Material` + 4
`Texture`/`Video` (embedded PNG 8192², base/normal/roughness/metallic);
382 588 control points, 1 470 774 polygon vertex; нормали/UV
`ByPolygonVertex`/`IndexToDirect`.

- **T-062b (mesh/material путь):** извлечь `Material`/`Texture`/`Video`
  (Content PNG → `TextureAsset` с лимитами/декодером из `image.rs`),
  связать PBR-слоты (`base color`, `normal`, `roughness`, `metallic`) с
  `MaterialDesc` (T-058a); проверить `UnitScaleFactor` × `Model scale`,
  оси, winding, UV; R-блобы не копировать без нужды, 202 МБ/8192² не OOM.
  Критерий: импорт без паники, вершины в метрах, winding CCW, материала/
  текстур 4 слота, память/время в отчёте (T-062g).
- **T-062c..f (скелет/анимация):** `cat.fbx` **не использовать** — данных
  нет. Нужны новые фикстуры:
  1. минимальная FBX-фикстура (синтетический writer в тестах или Blender):
     2–3 сустава `root → mid → end`, 1 меш (куб/цилиндр <100 вершин), веса
     2 влияния, 1 клип twist 90°; golden для T-062c/d/e и T-071/T-072;
  2. twist-фикстура: цилиндр на 2 суставах, twist 180° — analytic oracle
     LBS vs DQS;
  3. UV-шов: одна control point → несколько выходных вершин с одинаковыми
     весами (T-062d);
  4. glTF-фикстура того же персонажа (второй источник/эталон, T-062/T-077 —
     glTF пока не в бэклоге отдельно, отметить как будущее);
  5. персонаж DEMO-003 с idle/walk/attack — герой (FBX или синтетический
     куб-риг + клипы) для DEMO-003.
- **Правило:** ни один T-задача скелета/анимации не считается done без
  golden-теста на фикстуре; «работает на моей машине с моим файлом» — не
  критерий.

## 8. Открытые вопросы, рекомендации и ADR-014

### 8.1. Открытые вопросы (OQ)

| # | Вопрос | Почему важно | Варианты | Рекомендация |
|---|---|---|---|---|
| **OQ-01** | Каноническая нормализация PGA-мотора для DQS: `NormalizeMotor(Σ w_i M_i)` | Центральная математика DQS; наивная нормализация 8 коэффициентов/`Motor::normalize()` неверна | (a) наивная норма; (b) dual-quaternion normalization: `q_r` unit + проекция `q_d` ортогонально (`⟨q_r,q_d⟩=0`); (c) slerp между парами | **(b) DQS-нормализация в `ga.rs`** (Study condition), sign alignment по опорному мотору (макс. вес, tie — мин. индекс), тесты против dual-quaternion oracle/antipodal/порядка; `Motor::nlerp` отдельно; `Motor::slerp` семантика документирована (OQ-02) |
| **OQ-02** | `Motor::slerp` vs `sclerp`/`nlerp`: текущий `ga.rs::Motor::slerp` = shortest-arc quaternion-совместимость + линейный мировой перенос | Rigid-интерполяция в `MotorTrack`/риге должна быть явной, без «магии» quaternion compat | (a) оставить как есть (документировать); (b) добавить `Motor::nlerp`/`sclerp` (screw-exp/log) и `Rotor` slerp в GA без Quaternion; (c) переписать `slerp` на GA | **(b)**: новые явные методы + тесты constant-speed/screw/antipodal; существующий `slerp` не ломать без миграции; `Quaternion` — только документированная граница/совместимость (T-082) |
| **OQ-03** | Scale/shear на суставах | `Motor` — только rigid (rotation+translation), DQS не представляет scale; FBX `Lcl Scaling`/geometric scale | (a) запретить scale на суставах (bake/warn); (b) отдельный `SkinTransform { motor, scale }`; (c) полный affine только LBS | **На первом этапе: (a)** — запрет/предупреждение + bake статического scale в bind; далее — (b) при потребности; не расширять `Motor` до affine без ADR |
| **OQ-04** | Какие FBX transforms поддерживать полностью | Наивный `P·T·R·S` неверен для PreRotation/Pivots/Inherit/Geometric; DCC-файлы различаются | (a) только Lcl T/R/S + RotationOrder (остальное typed reject/warn); (b) полный двухстадийный FBX evaluation | **T-062c:** начать с (a)+RotationOrder/axes/units; при появлении фикстур/реальных файлов — (b): PreRotation/PostRotation/pivots/InheritType/Geometric; never silent ignore |
| **OQ-05** | Что хранит `SkeletonAsset`: только deform joints или все значимые transform nodes | Промежуточные Model/Null/helper/socket нужны для привязок и корректной иерархии; скрытие узлов ломает FBX transforms | (a) только deform; (b) единая иерархия значимых узлов + список deform joints | **(b)**: все значимые трансформационные узлы (включая sockets/helpers) + флаг deform; поиск по хэшу имени на импорте, в кадре — индексы |
| **OQ-06** | LBS/DQS выбор: глобальный или на уровне binding | Разные материалы/объекты (персонажи, rigid props, cloth, хвосты) требуют разного | (a) глобальный enum; (b) per-SkinBinding/Renderable | **(b)**: `SkinningMode` на `SkinBinding`; дефолт для персонажей DQS, LBS — fallback/совместимость; CPU-эталон оба |
| **OQ-07** | Время анимации и игровое время | Пауза/диалоги/замедление/обратное воспроизведение/события/root motion vs физика | (a) wall-clock; (b) fixed-step/тики от gameplay; (c) несколько часов | **(b)**: `AnimationPlayer` получает явное время/тик (f64 сек / i64 тики KTime), fixed-step 60 Гц, pause/speed, без `Instant::now()` в sample; независимые UI/cinematic часы — позже |
| **Q1** | LBS-only на первом этапе или сразу DQS? | DQS дороже на GPU, но убирает candy-wrapper | LBS-only / оба с флагом | CPU — оба (T-072); GPU LBS (T-074) сразу, GPU DQS (T-076) — предпочтительный путь персонажей |
| **Q2** | 64 сустава uniform достаточно? | DEMO-003 ~25–45 суставов, production 128+ | 64 / 128 / texture | 64 — начальный лимит с **проверкой** `GL_MAX_VERTEX_UNIFORM_VECTORS`; UBO/texture — при нехватке/128+ (не потолок) |
| **Q3** | Sparse vs dense кривые? | Sparse — меньше данных, binary search; dense — проще выборка | Sparse / dense 30 Hz | Sparse + cursor cache; dense — если профилирование покажет |
| **Q4** | Cubic/hermite? | FBX cubic есть, у моторов нет касательных | slerp-only / hermite в Lie algebra | На первом этапе: step/linear/slerp/nlerp; cubic — по необходимости (T-073), не блокирует |
| **Q5** | Scale на суставах? | см. OQ-03 | запрет+bake / SkinTransform / affine | На первом этапе: запрет+bake/предупреждение |
| **Q6** | f32 vs f64 время? | f32 точен до ~10 мин / длинные катсцены | f32 / f64 время+f32 поза | f64 секунды (или i64 тики) для времени клипа, f32 позы |
| **Q7** | FBX-скелет раньше glTF? | glTF чище, FBX — DCC-пайплайн | FBX / glTF / параллельно | Сначала FBX-фикстуры/парсер (T-062c..e); glTF — будущий второй импортёр/эталон, не блокирует DEMO-003 |
| **Q8** | Retargeting/morph нужны DEMO-003? | Герой/NPC на одном скелете, диалоги без facial | да/нет | Нет в DEMO-003 (T-077/T-080 — следующие этапы) |
| **Q9** | Fixed step 60 Гц или переменный? | Детерминизм/события vs плавность | fixed / variable | Fixed 60 Гц; рендер-интерполяция — позже |

### 8.2. Рекомендации (итог)

1. **Математика:** PGA3D `Motor` — единственный rigid transform в ядре.
   DQS-нормализация (Study condition) и sign alignment — в `ga.rs`, с
   тестами против dual-quaternion oracle; `Quaternion`/`Mat4` — только
   GPU/файловая/совместимая граница (OQ-01/02).
2. **Сначала извлечение FBX-семантики (T-062b..g)** на синтетических
   фикстурах: Model hierarchy + GlobalSettings/units/axes/RotationOrder,
   Deformer/Skin/Cluster с CP→vertex remap, AnimationStack/Layer/CurveNode/
   Curve с KTime и Euler order; `cat.fbx` — статический mesh/material
   регресс (T-062b), не скелет.
3. **Runtime:** `SkeletonAsset` immutable → `Pose` preallocated (FK без
   аллокаций) → CPU LBS+DQS эталон → GPU LBS matrix palette → GPU
   Motor/DQ palette (PGA-DQS) как целевой путь персонажей. Ноль аллокаций/
   локов/паник в кадре; типизированные ошибки на границе загрузки.
4. **Анимация:** `AnimationClip`+sampler (T-073), `AnimationController`
   со crossfade/слоями/масками/событиями/root motion (T-075); fixed-step
   время, детерминизм бит-в-бит на CPU; sparse-кривые + cursor cache.
5. **DEMO-003:** минимальный путь T-070→T-074 + T-076/T-075 + T-078
   (+ T-062c..e при наличии FBX-рига); герой/NPC на одном скелете,
   idle/walk/attack, look-at в диалогах, события footstep/hit, root motion
   in-place; `cat.fbx` (T-062b) — как статический кот-рыцарь с PBR
   текстурами (при желании — с процедурной анимацией/attach к ригу).
6. **Не делать сейчас:** cloth/muscle simulation, complex facial rig, motion
   matching, GPU FABRIK, full FBX additive skinning, arbitrary affine
   skeleton transforms, animation compression pipeline, crowd GPU animation
   — после работающего базового скелета/скиннинга/клипов.

### 8.3. ADR-014 (кандидат → принят в части принципов)

Полный текст: `docs/ADR/ADR-014-animation-rig-pga.md`. Суть:

- **Статус:** принято в части принципов (30.12.2026); OQ-01..OQ-07
  закрываются в T-070/T-082 до начала активной работы над ригом.
- **Решение:** скелет/риг/скиннинг/анимация/IK — на PGA3D `Motor`/`Rotor`.
  `SkeletonAsset` immutable, `Pose` mutable preallocated; rest ≠ bind;
  inverse bind — `Motor` для rigid bind; CPU LBS+DQS эталон; GPU
  палитры (LBS matrix / Motor-DQ) — граница renderer; `Mat4` только
  GPU/импорт; анимационные клипы/слои/state machine/events/root motion
  на `Motor`-треках; IK/spring — на PGA3D; никаких `Quaternion`/`Mat4`
  math path в ядре; типизированные ошибки/лимиты/детерминизм/headless
  тесты; zero-deps, MSRV 1.70, `unsafe` только `platform_*.rs`.
- **Обоснование:** `Motor` ≅ dual quaternion (8 f32), DQS — естественное
  смешивание моторов без нового типа; `Motor` даёт sandwich/apply_point/
  transform_direction без второго math path; уже есть `MotorTrack`/
  `ga_animation.rs`; CPU/GPU parity тестируемы.
- **Последствия/риски:** `Motor` не представляет scale/shear (OQ-03:
  запрет/bake на первом этапе); GPU DQS требует отдельного шейдерного ядра и
  строгого layout (T-076); нормализация DQS должна быть формально
  определена и протестирована (OQ-01); текущий `Motor::slerp` — не
  screw-geodesic (OQ-02, T-082); производительность `Motor` vs `mat4` —
  замерить в T-072/T-074 (критерий: без >2× регрессии CPU-эталона на 10k
  вершин, GPU — по frame time).
- **Альтернативы (отвергнуты):** (а) `Quaternion`+`Vec3`+`Matrix4` в ядре —
  второй math path; (б) отдельный тип dual quaternion — изоморфен `Motor`,
  но без GA sandwich/направлений; (в) CPU-only skinning — не тянет
  нескольких персонажей/толпу.

## Приложение A. Глоссарий

| Термин | Значение |
|---|---|
| **Bind pose** | Поза привязки меша к скелету (T-pose). `B_j`. |
| **Rest pose** | Нейтральная поза скелета. Часто = bind, не всегда. |
| **Inverse bind** | `B_j⁻¹`, для скиннинга. Не путать с `W_j⁻¹`. |
| **Joint / Bone** | Joint — сустав (трансформ); bone — отрезок между joints. В 3Tone — `Joint`. |
| **LBS** | Linear blend skinning: `v' = Σ w·(W·B⁻¹)·v`. Дефолт. |
| **DQS / motor-blend** | Dual quaternion / motor blend: `M = normalize(Σ w·M_ij)`. Без candy-wrapper, с bulging. |
| **Candy-wrapper** | Схлопывание меша при twist в LBS (`r·cos(θ/2)`). |
| **Motor** | PGA3D unit even versor: rotation + translation (8 коэффициентов). |
| **Rotor** | PGA3D rotation-only (4 коэффициента, как quaternion). |
| **Sandwich** | `M·P·~M` — применение мотора к точке. |
| **Slerp / nlerp** | Существующий Motor::slerp — Quaternion-shortest-arc + линейный перенос; для рига нужны явные Motor::nlerp/sclerp (OQ-02, §4.2). |
| **KTime** | FBX время: `46186158000` тиков/сек. |
| **Cluster** | FBX: веса сустава на вершины (`Indexes`/`Weights`). |
| **Take** | FBX: `AnimationStack` = один клип. |
| **Root motion** | Движение персонажа из анимации (in-place vs delta). |
| **Socket** | Именованная точка на скелете (`hand_r`, `head`). |
| **Bone palette** | GPU массив skinning-матриц (`uBone[64]`). |

---

## Приложение B. Источники и происхождение документа

**Веб-исследования (30.12.2026, вручную скопированы и обработаны):**
- DeepSeek web-чат «PGA3D анимация» — 75 веб-страниц, 35 913 символов
  (`%TEMP%\opencode\gui\ds_anim_answer.txt`): LBS/DQS, FBX 7.x
  Deformer/Skin/Cluster/AnimationStack/Curve, glTF skins, runtime, IK,
  план T-070..T-095, ADR-кандидат. Проверено владельцем: часть деталей
  FBX (в т.ч. `Transform` как «обратная TransformLink») скорректирована по
  Autodesk SDK и собственному разбору `cat.fbx`.
- ChatGPT web-чат «Исследование рига и анимации» — 112 860 символов
  (`%TEMP%\opencode\gui\gpt_anim_answer.txt`): DQS/Study condition и
  алгоритм нормализации, FBX transforms (RotationOrder, Pre/Post/Pivots,
  Inherit, двухстадийный импорт), FBX semantic extraction T-062b..j,
  CPU/GPU палитры, Motor/DQ palette, задачи T-070..T-081, OQ-01..OQ-07,
  ADR-ANIM-001, приоритеты и «чего не делать сейчас».
- Arena Agent (repo Jobsbka/Frangine, ветка `arena/8fc8073b-frangine`,
  коммит `d5fc22e`, PR с `docs/ANIMATION_RESEARCH.md`): полный
  структурированный черновик 1550 строк; проверен и исправлен владельцем
  (см. ниже).

**Первичные источники (проверенные):**
- Autodesk FBX SDK: `KFbxCluster` (`Transform`, `TransformLink`,
  `TransformAssociateModel`, `LinkMode`), `KFbxSkin` (`SkinningType`),
  `KTime` (`KTIME_ONE_SECOND = 46186158000`), `FbxSystemUnit`,
  `FbxAxisSystem`, `Computing Transformation Matrices` (Translation/
  RotationOffset/Pivot/PreRotation/PostRotation/Scaling), `Extracting
  Animation Data` (AnimationStack/Layer/CurveNode/Curve), `FbxAnimCurve`.
- Blender `io_scene_fbx`/FBX binary format (заголовок 23 байта, 32/64-bit
  node records, properties, zlib arrays, `UnitScaleFactor`, `FBX_KTIME`,
  RotationOrder); реальный `cat.fbx` создан Blender 4.2.3 LTS.
- Khronos glTF 2.0 Specification: `skins.joints`/`inverseBindMatrices`,
  `JOINTS_0`/`WEIGHTS_0`, `animations[].channels/samplers`,
  `STEP`/`LINEAR`/`CUBICSPLINE`, `jointMatrix = inverse(globalTransform) *
  globalJointTransform * inverseBindMatrix`.
- Kavan et al., «Geometric Skinning with Approximate Dual Quaternion
  Blending» (ACM TOG 2008) — DQS, dual quaternion unit/Study condition,
  candy-wrapper, blending.
- Khronos GLSL 1.20 / OpenGL uniforms: аппаратные лимиты uniform storage
  (`GL_MAX_VERTEX_UNIFORM_VECTORS`/`COMPONENTS`), UBO (GL 3.1+/GLSL 330).
- Дополнительно по GA-скиннингу: Enki Mute «Dual Quaternion Skinning with
  Geometric Algebra»/«Look, Ma, No Matrices!» (PGA3D motors ≅ dual
  quaternions), «One algebra for all» (arXiv:2511.15398, 2025) — обзор
  GA-подходов к анимации/скиннингу.

**Собственная проверка (30.12.2026):**
- Код движка: `ga.rs` (`Motor`: even versor, `normalize` требует
  `M·~M` scalar, `slerp` через Quaternion + линейный перенос, `to_matrix`),
  `ga_animation.rs` (`MotorTrack`/`Easing`), `assets.rs` (`Vertex3`,
  `MeshAsset` v3, `transformed`), `mesh_import.rs` (канон/оси/winding),
  `fbx.rs` (парсер 7100..=7700, R-блобы без копирования), `shader.rs`
  (GLSL 120 lit/unlit, `a_position/a_uv/a_normal`, `u_model`),
  `platform_gl.rs` (палитра/шейдеры/лимиты), `render.rs` (`Renderable`,
  `RenderScene`, `CommandBuffer`).
- Бинарный `cat.fbx`: версия 7400, 202 347 404 байт, Blender 4.2.3;
  `GlobalSettings` (`UnitScaleFactor=1.0`, `UpAxis=1`, `FrontAxis=2`,
  `CoordAxis=0`, `TimeSpanStop=46186158000`), `Model Lcl Scaling=100`,
  `Material`+4 `Texture`+4 `Video` (embedded PNG 8192²), 382 588 control
  points, 1 470 774 polygon vertex, нет Deformer/Skin/Cluster/LimbNode/
  AnimationStack/Curve/Pose. Импорт `fbx_check`: 1 меш, 1 470 774 вершины/
  индекса, нормали есть, UV0 [0.520522, 0.404213], 9.18 с (debug).
- **Исправления к черновику Arena Agent:** (1) `cat.fbx` `UnitScaleFactor`
  фактически 1.0 (не 100), итоговый масштаб `1.0` получается как
  `LclScaling 100 × 0.01`; (2) DQS — не наивное `normalize(Σ w M)`, а
  dual-quaternion нормализация (Study condition) + sign alignment;
  (3) `Transform`/`TransformLink` семантика и identity-check bind
  (`W_rest · inv_bind ≈ I`, а не `Transform·TransformLink⁻¹ ≈ I`);
  (4) удалены непроверенные ссылки/«оценки в днях»; (5) добавлены
  GPU Motor/DQ palette, OQ-01..07, T-062b..g с исправленными ID.

---

## Приложение C. Чеклист приёмки документа

- [x] 8 разделов по ТЗ + источники и проверка фактов.
- [x] Формулы/структуры/псевдокод: FK, PGA-LBS, PGA-DQS с корректной
      нормализацией/Study condition, sign alignment, slerp/nlerp/step,
      two-bone/FABRIK/CCD/look-at/spring.
- [x] FBX: Deformer/Skin/Cluster/LimbNode, Transform/TransformLink/
      TransformAssociateModel (корректные пространства), Indexes/Weights,
      CP→vertex mapping, AnimationStack/Layer/CurveNode/Curve, Lcl TRS,
      RotationOrder (6 порядков), PreRotation/PostRotation/pivots/
      InheritType (typed reject/warn на первом этапе), KTime/сек, UnitScaleFactor,
      axes, sampling, Continuity fix, glTF сравнение, OBJ без скелета.
- [x] `cat.fbx` фактически разобран: статический меш (нет Skin/Animation;
      `LclScaling=100`, `UnitScaleFactor=1.0`, 4 embedded PNG, 382k CP/1.47M
      polygon vertex); скрытых скелетных данных нет — фикстуры T-062c..e.
- [x] Runtime: SkeletonAsset/Pose/CPU+GPU skinning (LBS matrix + Motor/DQ),
      capacity discovery, model-space skinning без двойного `u_model`,
      Renderable/MeshAsset/Vertex3, кэши, детерминизм, headless-тесты.
- [x] Клипы/слои/маски/additive, blend trees, state machines/crossfade,
      events, root motion, retargeting/sockets, сжатие (offline),
      fixed-step/пауза/скорость/детерминизм.
- [x] IK: two-bone, FABRIK/CCD с лимитами, look-at/aim clamp, spring,
      override/blend с keyframe; на PGA3D.
- [x] Ограничения: zero-deps, MSRV 1.70, unsafe только platform_*,
      real-time safe, типизированные ошибки, свой json.rs, GA единый,
      headless-тесты.
- [x] План T-062b..g + T-070..T-082 с зависимостями/критериями/анти-
      «игрушечными»/рисками; DEMO-003 минимальный путь; что извлечь из
      `cat.fbx` и будущие фикстуры; OQ-01..07; ADR-014.
- [x] Код движка в этом исследовании не изменялся.
