# Исследование анимационной системы и рига для движка 3Tone

> **Статус:** исследовательский документ (только документация, код не меняется).
> **Дата:** 2026-12-30.
> **Ветка:** `arena/8fc8073b-frangine` (PR только с этим документом).
> **Язык:** русский, технические термины — на английском (как принято в движке).
> **Контекст:** движок 3Tone на Rust, zero third-party dependencies (только `std`),
> MSRV 1.70, edition 2021, `unsafe` только в `platform_*.rs`, типизированные ошибки
> (`Display` + `Error`), детерминизм и headless-тесты обязательны.
> Центральный мат. аппарат — геометрическая алгебра PGA3D (`Pga3d`, `Motor` —
> unit even versor: rotation + translation, geometric product / sandwich,
> `apply_point`, `transform_direction`, `slerp`). Сцена/камера/меши/свет/звук уже
> на GA-моторах; `Vector3` / `Quaternion` / `Matrix4` / `Mat4` — только граница
> GPU / файлов / платформ. Уже есть `ga_animation.rs`: `MotorTrack` /
> `MotorKeyframe` / `Easing` (ключевые кадры моторов с детерминированной
> выборкой и `slerp`).
> Ассеты: `MeshAsset` v3 (позиции/нормали/UV, индексы), `mesh_import.rs`
> (канонические оси: RH, +Y up, −Z forward, метры, UV top-left, CCW;
> `CoordinateSystem` RH/LH Y-up/Z-up, `MeshImportOptions{source, unit_scale, flip_v}`,
> конвертация через GA, разворот winding при смене рукости), бинарный FBX 7.x
> importer `fbx.rs` (версии 7100..=7700; читает Objects/Geometry Mesh:
> Vertices, PolygonVertexIndex, LayerElementNormal/UV; Model Lcl
> Translation/Rotation/Scaling и Connections OO как метаданные; R-блобы
> embedded media пропускает).
> Рендер: OpenGL через свой WGL/GLX адаптер (GLSL 120/330 shaders), lit-путь,
> renderer `submit_ui`; CPU-эталоны; real-time цикл без аллокаций в горячем пути.
> UI/аудио свои; DEMO-002 — 3D арена; следующая цель DEMO-003 — маленькая
> изометрическая RPG с персонажами, диалогами, звуком, динамическим светом
> и частицами.
>
> **Важно про `cat.fbx` (реальный тестовый файл, 7400, ~202 MB, 1 mesh,
> ~1.47M вершин):** по факту это **статический меш без Deformer/Skin/Animation**
> — в файле есть `Model` (scale = 100, т.е. см → м), `Material`, 4 ×
> `Texture`/`Video` с embedded PNG. Скелетных данных (`Deformer: Skin`,
> `Cluster`, `LimbNode`, `AnimationStack`) в нём **нет**. Поэтому:
>
> - `cat.fbx` валидирует только mesh-путь (`fbx.rs` + `mesh_import.rs`:
>   оси/единицы/масштаб/winding/UV/нормали, пропуск R-блобов);
> - скелет/скиннинг/анимации на нём **нельзя** проверить — для этого нужны
>   **будущие FBX-фикстуры** (см. §7, T-062b+ и T-075..T-078);
> - документ ниже описывает, что именно нужно извлечь из FBX **когда**
>   появится файл со скелетом, и как это вписать в `fbx.rs`/`mesh_import.rs`.

---

## Содержание

- [0. Краткий вывод](#0-краткий-вывод)
- [1. Индустриальные подходы к ригу и скиннингу](#1-индустриальные-подходы-к-ригу-и-скиннингу)
- [2. Форматы и импорт: FBX 7.x, glTF 2.0, OBJ](#2-форматы-и-импорт-fbx-7x-gltf-20-obj)
- [3. Runtime-архитектура: SkeletonAsset / Pose / Skinning](#3-runtime-архитектура-skeletonasset--pose--skinning)
- [4. Анимационные данные и рантайм](#4-анимационные-данные-и-рантайм)
- [5. Процедурная анимация и IK](#5-процедурная-анимация-и-ik)
- [6. Ограничения 3Tone](#6-ограничения-3tone)
- [7. Поэтапный план MVP → production (T-070..) и DEMO-003](#7-поэтапный-план-mvp--production-t-070-и-demo-003)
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
2. **Скиннинг по умолчанию — LBS** (`v' = Σ w_ij · (W_j · B_j⁻¹) · v`),
   потому что его ждут все DCC/движки (FBX `SkinningType = Linear`, glTF
   `JOINTS_0`/`WEIGHTS_0`) и он дёшев на GPU. **DQS / motor-blend**
   (`M = normalize(Σ w_ij · M_ij)`, `v' = M * v`) — опциональный режим
   для twist-суставов (предплечье, хвост, шея): он убирает candy-wrapper
   и сохраняет объём, но даёт joint-bulging на сгибах и не представляет
   scale/shear. В 3Tone оба режима выражаются **одним и тем же объектом**
   `Motor` — это и есть главный аргумент за PGA3D (см. §1.3, §8 ADR).
3. **FBX для скелета:** читать `Objects/Model (LimbNode)` + `NodeAttribute
   (LimbNode)` (иерархия), `Objects/Geometry (Mesh)` → `Deformer (Skin)` →
   `Deformer (Cluster)` (`Indexes`, `Weights`, `Transform`, `TransformLink`,
   связь на `LimbNode` через `Connections`), `Pose (BindPose)` как
   контрольный источник, `AnimationStack` → `AnimationLayer` →
   `AnimationCurveNode` (`OP` на `Lcl Translation` / `Lcl Rotation` /
   `Lcl Scaling`) → `AnimationCurve` (`KeyTime` в KTime, `KeyValueFloat`,
   `KeyAttrFlags`). Время: `KTime = 46186158000` тиков/сек; единицы:
   `GlobalSettings/UnitScaleFactor` (1 = см, 100 = м); оси:
   `OriginalUpAxis`/`OriginalUpAxisSign`/`OriginalFrontAxis`.
   `cat.fbx` всего этого **не содержит** (см. шапку) — нужны фикстуры.
4. **Runtime:** `SkeletonAsset` (immutable, из импорта) + `Pose` (mutable,
   preallocated, без аллокаций) + `Skinning` (CPU-эталон + GPU bone palette).
   GPU: uniform array `mat4 uBone[64]` (MVP: 64 сустава; расширение до 128 —
   через UBO/texture, но для MVP — uniform), GLSL 120/330, skinning в
   **model space** (до `modelViewProjection`), нормали — тем же blended
   rotation. CPU-эталон на `Motor` обязателен для headless-тестов и
   детерминизма.
5. **Анимация:** клипы = треки `MotorTrack` (уже есть в `ga_animation.rs`),
   интерполяция `slerp` (geodesic, `exp(t·log(b·~a))·a`) / `nlerp` (быстрый,
   для малых углов) / `step`; слои + маски + additive; state machine с
   crossfade; root motion — delta extraction (in-place по умолчанию для
   RPG); сжатие — квантование + keyframe reduction на этапе импорта
   (offline), не в рантайме.
6. **IK/процедурно:** two-bone analytic IK (закон косинусов) — для ног/рук
   в DEMO-003; FABRIK/CCD — только с лимитами углов и итерационным бюджетом;
   look-at/aim — через rotor из `Motor`; spring/secondary — полуявный Euler
   с фиксированным шагом; всё — моторами, без второго math path.
7. **План:** T-070..T-095 (§7). Минимальный путь для DEMO-003 — T-070..T-080
   + T-090 (idle/walk/attack, герой/NPC, диалоги поверх). Анти-«игрушечные»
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
  движки режут до 4/8 при экспорте). 3Tone: **MVP 4, max 8** (см. §3.3).
  Веса с >4 влияниями при импорте **нормализуются и урезаются** (top-4 по
  весу + перенормализация), с предупреждением в `ImportReport`, а не молча.
- **Лимит суставов в скелете:** MVP 64 (uniform palette), production 128+
  (UBO/texture). См. §3.3.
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

#### DQS / motor-blend — опциональный режим

Dual quaternion skinning (Kavan et al., 2007) и его PGA3D-близнец
motor-blend:

```
M_ij = W_j * B_j⁻¹                    // rigid мотор (unit)
M    = normalize( Σ_j w_ij * M_ij )   // линейная смесь моторов + нормализация
v'   = M * v                          // sandwich
```

- Плюсы: результат **всегда rigid** (rotation + translation), нет
  candy-wrapper (вершина поворачивается на `θ/2` и сохраняет радиус `r`
  при любом `θ`), объём сохраняется (`~0.997` vs `~0.87` у LBS в
  бенчмарках на twist-риге), почти так же быстро, как LBS.
- Минусы: **joint-bulging** на сгибах (локоть/колено при 120° — внешняя
  сторона выпирает); не представляет scale/shear (нужны LBS-гибриды,
  как в Disney «Enhanced DQS for Production»); дороже на GPU (dual quat /
  motor math вместо `mat4`); не все пайплайны его поддерживают — нужен
  fallback на LBS.

**Вывод для 3Tone:** LBS — дефолт и обязателен; motor-blend — опциональный
`SkinningMode::MotorBlend` на меш/сустав (например, только для
предплечья/хвоста), с CPU-эталоном и GPU-путем. Оба режима на одном
`Motor` — это и есть выигрыш PGA3D: dual quaternion ≅ motor (8 чисел,
изоморфны), но motor дополнительно даёт `log`/`exp` для geodesic
интерполяции (§4.2) и sandwich для точек/направлений без второго
math path.

#### Корректность при >2 влияниях (важно!)

Линейная смесь моторов + нормализация **не** является «истинной»
геодезической интерполяцией при >2 влияниях — это аппроксимация
(как и DQS). Что это значит на практике:

- При 2 влияниях `normalize((1−t)·M₁ + t·M₂)` = nlerp (быстрый, не
  constant-speed, но rigid и без candy-wrapper).
- При 3–4 влияниях результат — нормированная линейная комбинация;
  она остаётся rigid (после `normalize`), но путь между крайними
  позами не является кратчайшей дугой на многообразии моторов.
  Для скиннинга это **приемлемо** (так делает и DQS), но нужно знать:
  motor-blend ≠ slerp по >2 точкам.
- **Знаковый вопрос (sign alignment):** мотор `M` и `−M` — один и тот же
  rigid transform (как `q` и `−q`). Перед смешиванием нужно выровнять
  знаки относительно первого влияния, иначе смесь схлопнется к нулю:

```rust
// Псевдокод: motor-blend с sign alignment (CPU-эталон)
fn blend_motors(influences: &[(Motor, f32)], out: &mut Motor) {
    // influences: (M_ij, w_ij), Σ w = 1
    let m0 = influences[0].0;
    let mut acc = Motor::ZERO;
    for (m, w) in influences {
        let m = if m.dot(m0) < 0.0 { -*m } else { *m }; // sign alignment
        acc += *m * w;
    }
    *out = acc.normalized();
}
```

Без sign alignment blend при противоположных знаках даёт `~0` мотор
и NaN после нормализации — классический баг DQS-импортёров. Тест:
twist 180° на 2 суставах, 50/50 — радиус должен остаться `r`, не `0`.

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

Для MVP: вариант 1 + предупреждение. Это не «игрушечное» ограничение —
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
  вершинный шейдер с texture fetch дельт, либо CPU-apply для MVP
  (см. §7: morph — не в MVP DEMO-003, только facial/эмоции позже).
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
затем ортогонализация `T' -= N'·dot(N',T')`, `normalize`. Для MVP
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

Полная цепочка локальной матрицы FBX (для справки; для MVP достаточно
TRS + RotationOrder, остальное — с предупреждением):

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

**Вывод для 3Tone:**

```
B_j⁻¹ (inv_bind) = TransformLink⁻¹ * Transform
```

Проверка: `Transform * TransformLink⁻¹` (или наоборот, в зависимости
от порядка умножения) должно давать identity в bind pose — это
golden-тест импортёра (см. §7). Если `TransformLink` отсутствует —
fallback на `Pose (BindPose)` (мировые матрицы суставов) или identity
с предупреждением.

**`SkinningType`:** `Linear` → LBS; `Rigid` → только ближайшее влияние
(можно эмулировать LBS с top-1); `DualQuaternion` (редко, из Maya) →
motor-blend (см. §1.3). Неизвестное значение — ошибка импорта
(типизированная), не молчаливый fallback.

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
  Для MVP: linear → `slerp`/`lerp`, constant → `step`, cubic → hermite
  (см. §4.2); weighted — с предупреждением, аппроксимируем cubic.
- **Rotation:** кривые — Euler-градусы в порядке `RotationOrder` сустава.
  Конвертация в мотор: Euler → rotor (с учётом порядка!) → `Motor`.
  **Continuity fix:** разворачиваем углы так, чтобы соседние ключи
  не прыгали через ±180° (unwrap по осям перед конвертацией).
- **BakeAnimation:** если в файле есть baked-кривые (все суставы на
  каждом кадре) — это идеальный случай для 3Tone (прямые `MotorTrack`);
  если кривые sparse — дополняем rest pose между ключами (см. §4.2).

#### GlobalSettings: единицы, оси, время

```
GlobalSettings: {
  Properties70 {
    P: "OriginalUpAxis", "int", "", "", 1        // 0=X, 1=Y, 2=Z
    P: "OriginalUpAxisSign", "int", "", "", 1    // 1 | -1
    P: "OriginalFrontAxis", "int", "", "", 2     // 0=X, 1=Y, 2=Z
    P: "OriginalFrontAxisSign", "int", "", "", -1
    P: "UnitScaleFactor", "double", "", "", 1    // 1 = см, 100 = м
    P: "OriginalUnitScaleFactor", "double", "", "", 1
    P: "TimeMode", "enum", "", "", 6
    P: "TimeSpanStart", "KTime", "", "", 0
    P: "TimeSpanStop", "KTime", "", "", 46186158000
  }
}
```

- **Единицы:** FBX считает в сантиметрах. `UnitScaleFactor = 100` →
  1 unit = 1 м; `= 1` → 1 unit = 1 см. В метры: `scale = UnitScaleFactor / 100`.
  Для `cat.fbx`: `scale = 100` (см. §2.4). Blender-экспортёр пишет
  `UnitScaleFactor = 100` по умолчанию.
- **Оси:** `OriginalUpAxis` + знаки → конвертация в канонические
  3Tone (RH, +Y up, −Z forward) через GA (см. §2.4). Не полагаемся
  на дефолты — читаем из файла.

#### Pose (BindPose) — контрольный источник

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
| P0 (MVP) | `GlobalSettings` (UnitScaleFactor, оси, TimeSpan) | единицы/оси/время |
| P0 | `Objects/Model (LimbNode)` + `Properties70` (Lcl TRS, RotationOrder) + `Connections OO` | иерархия + rest local |
| P0 | `Objects/Geometry (Mesh)` (Vertices, PolygonVertexIndex, LayerElementNormal/UV) | меш (уже есть) |
| P0 | `Deformer (Skin)` + `Deformer (Cluster)` (Indexes, Weights, Transform, TransformLink) + `Connections` | веса + inv_bind |
| P0 | `AnimationStack`/`AnimationLayer`/`AnimationCurveNode`/`AnimationCurve` (KeyTime, KeyValueFloat, KeyAttrFlags, Default) + `Connections OP` | клипы |
| P1 | `Pose (BindPose)` (PoseNode/Matrix) | валидация bind |
| P1 | `Deformer (BlendShape)`/`BlendShapeChannel`/`Geometry (Shape)` | morph (после MVP) |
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
  импортёр glTF может быть даже раньше FBX-скелета (см. §7, T-076).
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
   Для `cat.fbx`: `UnitScaleFactor = 100` → `unit_scale = 1.0`
   (уже метры, но `Model scale = 100` — это **локальный scale модели**,
   не единицы файла! Не путать: `Model Lcl Scaling = (100,100,100)`
   умножается на вершины, `UnitScaleFactor` — на всё). Импортёр обязан
   различать эти два масштаба и оба применять (или baked в вершины).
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
- `joint_count: u16`, `max_influences: u8` (4 для MVP);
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
    // Для каждой вершины: собрать M_ij = W_j * B_j⁻¹, смешать, применить.
    // LBS: v' = Σ w * (M_ij * v);  MotorBlend: M = normalize(Σ w * M_ij); v' = M * v
    // Нормали: LBS — Σ w * (R_ij * n); MotorBlend — transform_direction(M, n)
}
```

CPU-эталон — **источник истины** для тестов: GPU обязан совпадать
с ним в допуске (§7). Headless-тесты гоняют CPU-эталон без GPU.

#### GPU bone palette

- **MVP (64 сустава):** `uniform mat4 uBone[64];` — 64 × 64 байт = 4 KB,
  влезает в uniform limit большинства GL (минимум 16–64 `mat4` в
  зависимости от реализации; 64 — безопасный MVP). Для >64 суставов —
  fallback: UBO (`GL_UNIFORM_BUFFER`, GL 3.1+ / GLSL 330) или texture
  palette (GLSL 120: `texture2D` в вершинном шейдере, если
  `MAX_VERTEX_TEXTURE_IMAGE_UNITS > 0`). Решение — по факту
  `glGetIntegerv(GL_MAX_VERTEX_UNIFORM_VECTORS)` при инициализации,
  с типизированной ошибкой, если палитра не влезает.
- **Лимиты:** `MAX_JOINTS = 64` (MVP), `MAX_INFLUENCES = 4`.
  Превышение при импорте — предупреждение + обрезка (§1.2), не паника.
- **Что загружаем:** `skinMatrix[j] = to_mat4(W_j * B_j⁻¹)` (CPU считает
  моторы, конвертирует в `mat4` на границе GPU — единственный
  `Motor → Mat4` путь, см. §6). Загрузка — `glUniformMatrix4fv`
  каждый кадр (или UBO `glBufferSubData`).
- **Skinning в model space** (до `modelViewProjection`): вершинный
  шейдер скиннит в bind/model space, затем `gl_Position = uMVP * skinnedPos`.
  Это позволяет один и тот же скинненный меш переиспользовать с разными
  `model` (позиция в сцене) без перескиннинга. Альтернатива (скиннинг
  в world space) — только если нужен world-space эффект (например,
  world-space normal perturbation) — не для MVP.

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
`#version 330 core`. Motor-blend на GPU — **не** в MVP (дороже и
сложнее; CPU-apply + upload готовых позиций как fallback, см. §7).
Если motor-blend на GPU понадобится — dual quat в шейдере
(8 float на сустав, `normalize` после смеси) — отдельный T-задача.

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
  на `Pose`, сбрасывается после upload). Для MVP — пересчёт каждый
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

- **slerp (geodesic, constant-speed):**
  ```
  slerp(a, b, t) = exp(t * log(b * ~a)) * a
  ```
  Уже есть в 3Tone (`Motor::slerp`). Использовать для клипов
  (правильный constant-speed, нет «замедления» в середине).
  Дороже (log/exp), но клипы — не hot path на вершины, только на
  суставы (64 × slerp/кадр — дёшево).
- **nlerp (normalized lerp):**
  ```
  nlerp(a, b, t) = normalize((1−t)·a + t·b)
  ```
  Быстрее (без log/exp), но не constant-speed. Для малых углов
  (< ~30°) разница незаметна. Использовать для blend деревьев
  и процедурных коррекций, где скорость не критична.
- **step:** значение до следующего ключа (для событий, не для поз).
- **cubic / hermite:** для translation/scalar (и для Euler-кривых
  FBX с cubic). Hermite: `p(t) = h00·p0 + h10·m0 + h01·p1 + h11·m1`,
  где `m0`/`m1` — tangents из `KeyAttrDataFloat` (FBX) или
  `CUBICSPLINE` (glTF). Для моторов cubic — **не** напрямую
  (нет tangents в `MotorTrack`); вместо этого — slerp между ключами
  (достаточно для MVP; cubic на моторах — позже, через `log`/`exp`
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
    // 3. slerp(v_i, v_{i+1}, u) → out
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
- Для MVP DEMO-003 достаточно `Blend1D` (speed → idle/walk/run) +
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
  (бинарный поиск, см. §4.2). Для MVP — sparse (меньше данных,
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
  (rotor + up). Для MVP — только yaw/pitch (без roll).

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

## 7. Поэтапный план MVP → production (T-070..) и DEMO-003

### 7.1. T-задачи: зависимости, объём, критерии приёмки, анти-«игрушечные»

Объём: **S** (≤ 1 день), **M** (2–3 дня), **L** (неделя+).
«Анти-«игрушечные»» — что вернуть на доработку без обсуждений.

| ID | Задача | Зависимости | Объём | Критерии приёмки | Анти-«игрушечные» (вернуть на доработку) |
|---|---|---|---|---|---|
| **T-070** | `skeleton.rs`: `SkeletonAsset`, `Joint`, `JointLimits`, `Pose` (FK, `update_world`), `Motor` FK golden-тесты | — | M | FK на 3-суставной иерархии совпадает с ручным расчётом (`1e-6`); `Pose` preallocated, повторное использование без аллокаций; `cargo test` + `clippy -D warnings` + `fmt` + MSRV 1.70 | FK рекурсией с аллокациями; `HashMap` для parent; `Quaternion`/`Matrix4` в ядре |
| **T-071** | `skinning.rs`: CPU-эталон LBS + motor-blend (с sign alignment), нормали, morph-порядок (morph до skin) | T-070 | M | Analytic oracle: LBS радиус `r·cos(θ/2)` (90° → 0.707, 180° → 0), motor-blend радиус `r` (допуск `1e-5`); sign alignment без NaN; нормали vs ручной расчёт | LBS без перенормализация весов; motor-blend без sign alignment; нормали полной матрицей (со scale) |
| **T-072** | GPU bone palette: `uBone[64]`, GLSL 120/330, `aJoint`/`aWeight`, skinning в model space, `Motor → Mat4` на границе | T-071 | M | CPU-эталон == GPU (допуск `1e-4` на нормализованной геометрии) на фиксированной позе; `native-render-check` зелёный; fallback при `MAX_VERTEX_UNIFORM_VECTORS < 64` — типизированная ошибка | Скиннинг в world space; `mat4` math в ядре; паника при >64 суставов |
| **T-073** | `animation.rs`: `AnimationClip`/`Track` (Motor/Rotor/Scalar), `sample` (slerp/nlerp/step), `Easing`, loop modes, `AnimationPlayer` (fixed step, pause, speed) | T-070 | M | Детерминизм: 1000 тиков → бит-в-бит та же поза (CPU); slerp constant-speed (угол vs t линейный, допуск `1e-4`); loop/once/pingpong golden; пауза/скорость | Переменный frame time в анимации; wall-clock; `HashMap` в hot path |
| **T-074** | Слои/маски/additive + `Blend1D` (speed → idle/walk/run) + crossfade в `StateMachine` (MVP: 3 состояния) | T-073 | M | Blend 50/50 == `slerp`/`nlerp` (допуск `1e-5`); crossfade 0.2 сек — монотонный `blend_t`; маски per-joint golden | Additive в world space; crossfade скачком (без blend) |
| **T-075** | FBX skeleton import: `fbx_skeleton.rs` (LimbNode/Cluster/BindPose → `SkeletonAsset`), `ImportReport`, golden на фикстуре | T-070, T-071 | L | Фикстура (2–3 сустава, см. §7.3): joint count, `inv_bind` identity-check (`Transform·TransformLink⁻¹ ≈ I`, `1e-4`), веса Σ=1, BindPose-валидация; битый файл → `ImportError`, не паника | Порядок умножения `Transform`/`TransformLink` перепутан (меш улетает); молчаливый fallback без `ImportReport` |
| **T-076** | FBX animation import: `fbx_animation.rs` (Stack/Layer/CurveNode/Curve → `AnimationClip`), KTime→сек, Euler→rotor (RotationOrder + continuity fix) | T-073, T-075 | L | Фикстура: take duration == `TimeSpanStop−TimeSpanStart` (сек, `1e-4`); ключи отсортированы; Euler→rotor golden на известном примере; sparse-кривые union по времени | KTime как f32 (потеря точности); Euler без RotationOrder; прыжки ±180° без continuity fix |
| **T-077** | glTF import (скелет + анимации) как второй источник + эталон для FBX | T-075, T-076 | M | Один и тот же персонаж из FBX и glTF → `SkeletonAsset`/`AnimationClip` совпадают (допуск `1e-4`); `JOINTS_0`/`WEIGHTS_0` top-4 | glTF `skin` node transform не игнорируется (баг спеки) |
| **T-078** | Root motion (extraction + in-place/delta) + маркеры/события (ring buffer) + socket-маппинг (`hand_r`, `head`) | T-073, T-074 | M | Delta за цикл walk == `root_speed` (допуск `1e-3`); маркер `hit` срабатывает один раз за цикл; socket world == `W_joint·local` (golden) | Root motion в world space без `model⁻¹`; события аллокациями (`Vec` push в кадре) |
| **T-079** | IK/процедурно: two-bone analytic + look-at (yaw/pitch clamp) + spring (verlet, fixed dt) | T-070, T-073 | M | Two-bone: end == target (`1e-4`) при достижимой цели; вне досягаемости — вытянута, не NaN; look-at clamp (голова не выворачивается); spring 1000 тиков без NaN/взрыва | IK без pole (неоднозначность); look-at без clamp; spring с переменным `dt` |
| **T-080** | FABRIK/CCD (с лимитами) + `Override` blend (IK поверх клипа) | T-079 | M | CCD с лимитами: сустав не выходит за min/max (golden); FABRIK 10 итераций — end == target (`1e-3`); override вес 0..1 монотонный | FABRIK без лимитов на суставе с лимитами; недетерминированный early-out по wall-clock |
| **T-081** | Сжатие (квантование + keyframe reduction) + versioned binary ассеты + `json.rs` метаданные | T-073, T-076 | M | Квантованная поза vs исходная < `1e-3` (угол); reduction −30% ключей без визуальной разницы (golden на фикстуре); старые версии ассета → `UnsupportedVersion` | Сжатие в рантайме (в кадре); JSON для ключей (размер) |
| **T-082** | Retargeting (humanoid-маппинг) + blend trees (Blend2D) | T-074, T-075 | L | Два разных скелета (разные имена) → retarget поза совпадает (допуск `1e-3`); Blend2D golden на 4 клипах | Retargeting по порядку суставов (без имён) |
| **T-083** | Morph targets (FBX BlendShape + glTF targets) + CPU/GPU | T-071, T-075 | M | Morph до skinning (golden: повёрнутый сустав + morph — дельта в bind space); веса 0..1 clamp | Morph после skinning (неверные деформации) |
| **T-084** | Motor-blend на GPU (dual quat в шейдере) + UBO/texture palette для >64 суставов | T-072, T-071 | L | CPU motor-blend == GPU (`1e-4`); 128 суставов через UBO без паники | Motor-blend только на CPU без GPU-пути (для production) |
| **T-085** | Профайлер-гейты: аллокации в кадре = 0, frame time бюджет, `headless-profile` для анимации | T-070..T-080 | S | `headless-profile` показывает 0 аллокаций в `Pose`/`Player`/`Skinning` за 1000 кадров; регрессия = CI fail | Аллокации в кадре без профайлер-гейта |
| **T-090** | DEMO-003 персонажи: герой/NPC (один скелет), idle/walk/attack, диалоги (см. §7.2) | T-070..T-079 | L | См. §7.2 чеклист | См. §7.2 анти-критерии |
| **T-095** | Production hardening: доки, ADR, golden-фикстуры в репо, CI MSRV/clippy/fmt | T-070..T-084 | M | Все гейты зелёные на чистом чекауте; ADR принят (§8) | Доки без golden-тестов |

**Риски (общие):**

- **FBX-фикстур нет** (см. §7.3) — T-075/T-076 блокируются до появления
  файлов со скелетом. Митигация: glTF-фикстуры (T-077) + синтетические
  FBX-фикстуры, сгенерированные своим writer'ом (как Blender/ufbx делают).
- **Порядок умножения `Transform`/`TransformLink`** — перепутан в
  половине самописных импортёров. Митигация: identity-check golden (§7.1 T-075).
- **Euler → rotor с RotationOrder** — тихо неверные позы. Митигация:
  golden на всех 7 порядках (0..=6).
- **GPU uniform limit < 64** на старых GL — fallback на UBO/texture
  (T-084) или CPU-apply. Митигация: проверка лимита при инициализации.
- **Scale на суставах** в DCC-файлах — motor-blend не представит.
  Митигация: предупреждение + bake (§1.3).

### 7.2. Минимально достаточный путь для DEMO-003 (изометрическая RPG)

DEMO-003: герой + 2–3 NPC, изометрическая камера, диалоги, звук,
динамический свет, частицы. Анимации: **idle / walk / attack**
(+ death/hit позже). Всё остальное (§4.4 blend trees, §4.7 retargeting,
§5.2 FABRIK, morph) — **не нужно** для MVP.

**Минимальный набор T-задач:** T-070, T-071 (LBS only), T-072, T-073,
T-074 (Blend1D + crossfade), T-078 (root motion in-place + маркеры +
sockets), T-079 (two-bone для ног на неровностях + look-at для головы),
T-090. Итого: **T-070..T-074 + T-078 + T-079 + T-090**.

**Что нужно от ассетов:**

- Один скелет (герой и NPC — один `SkeletonAsset`, разные меши/материалы).
- Три клипа: `idle` (loop, дыхание), `walk` (loop, `root_speed` для
  in-place), `attack` (once, маркер `hit` + delta-рывок).
- Веса: 4 влияния, LBS (motor-blend не нужен для MVP).
- Sockets: `hand_r` (оружие/эффект удара), `head` (имя/диалог).
- Диалоги: не анимация, а UI + `AnimationPlayer` pause на время диалога
  (§4.9) + look-at головы на собеседника (§5.3). Отдельный T-задача
  диалогов — вне анимации, но зависит от `head` socket и pause.

**Чеклист приёмки DEMO-003 (анимационная часть):**

- [ ] Герой idle/walk/attack переключаются по `speed`/`is_attacking`
  с crossfade 0.2 сек (без рывков).
- [ ] Walk in-place: персонаж проходит `root_speed` за цикл, ноги
  не скользят (визуально + golden).
- [ ] Attack: маркер `hit` → урон/звук/частицы один раз; рывок — delta.
- [ ] Голова смотрит на собеседника в диалоге (look-at clamp, без выворота).
- [ ] Ноги на неровностях (two-bone, pole вперёд) — без NaN/вытягивания.
- [ ] CPU-эталон == GPU (`1e-4`), детерминизм (1000 тиков бит-в-бит),
  0 аллокаций в кадре (`headless-profile`).
- [ ] Все тесты headless (`cargo test`), MSRV 1.70, clippy/fmt зелёные.

**Анти-«игрушечные» для DEMO-003 (вернуть на доработку):**

- Анимация «прыгает» при переходах (нет crossfade) или crossfade
  без `slerp` (линейно по матрицам).
- Walk скользит (скорость персонажа ≠ `root_speed` клипа).
- Attack без маркера (урон «когда-то» по таймеру, не по анимации).
- Голова выворачивается (look-at без clamp).
- Паника/`unwrap` на битом ассете или вне досягаемости IK.
- `Quaternion`/`Matrix4` math в ядре (второй math path).

### 7.3. Что извлечь из реального `cat.fbx` (T-062b+) и будущие фикстуры

**`cat.fbx` (факт):** статический меш, `Model scale = 100`, `Material`,
4 × `Texture`/`Video` (embedded PNG), **нет** `Deformer`/`Skin`/`Cluster`/
`LimbNode`/`AnimationStack`. Поэтому:

- **T-062b (mesh-путь, уже частично есть):** валидировать на `cat.fbx`:
  `UnitScaleFactor` vs `Model scale` (различать! §2.4), оси, winding,
  UV, нормали, пропуск R-блобов без OOM (202 MB файл, `endOffset`-скип).
  Критерий: импорт без паники, вершины в метрах (не см), winding CCW
  в каноне, `ImportReport` без ошибок.
- **T-062c (скелет-путь, будущие фикстуры):** `cat.fbx` для скелета
  **не использовать** (данных нет). Нужны новые файлы:
  1. **Минимальная FBX-фикстура** (своим writer'ом или Blender):
     2–3 сустава (`root → mid → end`), 1 меш (куб/цилиндр, <100 вершин),
     веса 2 влияния, 1 клип (twist 90°). Назначение: T-075/T-076 golden.
  2. **Twist-фикстура:** цилиндр на 2 суставах, twist 180° — analytic
     oracle для LBS vs motor-blend (§1.3, §3.5).
  3. **glTF-фикстура:** тот же персонаж, что в (1), в glTF — эталон
     для T-077 (FBX == glTF).
  4. **DEMO-003 персонаж:** герой (FBX или glTF) с idle/walk/attack —
     для T-090. Если DCC нет — собрать синтетически (куб-риг) и
     заменить позже без изменения кода (только ассет).

**Правило:** ни один T-задача скелета/анимации не считается done
без golden-теста на фикстуре из этого списка. «Работает на моей
машинке с моим файлом» — не критерий.

---

## 8. Открытые вопросы и рекомендации (ADR-кандидат)

### 8.1. Открытые вопросы

| # | Вопрос | Почему важно | Варианты | Рекомендация |
|---|---|---|---|---|
| Q1 | LBS-only для MVP или сразу motor-blend? | Motor-blend дороже на GPU, но убирает candy-wrapper | LBS-only / оба с флагом | **LBS-only для MVP** (T-071 CPU оба, T-072 GPU только LBS); motor-blend GPU — T-084 |
| Q2 | 64 сустава (uniform) достаточно для DEMO-003? | Герой/NPC — ~30–50 суставов; production — 128+ | 64 uniform / 128 UBO / texture | **64 uniform для MVP**, UBO/texture — T-084 |
| Q3 | Sparse vs dense кривые в клипах? | Sparse — меньше данных, бинарный поиск; dense — проще выборка | Sparse (FBX-native) / dense 30 Hz | **Sparse для MVP** (§4.8); dense — если профайлер покажет |
| Q4 | Cubic/hermite для моторов? | FBX cubic-кривые есть; моторы tangents не имеют | Slerp-only / hermite в Lie algebra | **Slerp-only для MVP**; hermite в `log`/`exp` — позже (§4.2) |
| Q5 | Scale на суставах запретить или поддержать? | Motor не представляет scale (§1.3) | Запретить + bake / `SkinTransform` с scale | **Запретить + предупреждение** для MVP; `SkinTransform` — production |
| Q6 | f32 или f64 время клипов? | f32 — точно до ~10 мин; катсцены длиннее | f32 / f64 время + f32 поза | **f32 для MVP**; f64 время — если катсцены > 10 мин |
| Q7 | glTF раньше FBX-скелета? | glTF чище, но DCC-пайплайн — FBX | FBX first / glTF first / параллельно | **Параллельно** (T-075 FBX + T-077 glTF), glTF — эталон |
| Q8 | Retargeting нужен для DEMO-003? | Герой/NPC — один скелет | Нет / humanoid-маппинг | **Нет для MVP** (T-082 production) |
| Q9 | Morph нужен для DEMO-003? | Диалоги без facial — достаточно look-at | Нет / BlendShape | **Нет для MVP** (T-083 production) |
| Q10 | Fixed step 60 Hz или переменный? | Детерминизм vs плавность рендера | Fixed 60 / variable | **Fixed 60** (§4.9); интерполяция рендера — позже |

### 8.2. Рекомендации (кратко)

1. **LBS — дефолт, motor-blend — опция.** Оба на `Motor` (CPU-эталон
   оба сразу, GPU — LBS в MVP).
2. **FBX + glTF параллельно**, glTF — эталон семантики. `cat.fbx` —
   только mesh-путь; скелет — на будущих фикстурах (§7.3).
3. **Sparse-кривые, slerp, fixed step, in-place root motion** — для MVP.
4. **64 сустава, 4 влияния, uniform palette, model-space skinning.**
5. **DEMO-003 минимум:** T-070..T-074 + T-078 + T-079 + T-090 (§7.2).
6. **Никакого второго math path.** `Motor` — единственный rigid
   transform в ядре; `Mat4` — только граница GPU/импорта.

### 8.3. ADR-кандидат: анимация/риг на PGA3D

> **ADR-00X (кандидат): Анимация и риг на PGA3D-моторах**
>
> **Статус:** кандидат (требуется принятие перед T-070).
> **Контекст:** 3Tone уже на GA-моторах (сцена/камера/меши/свет/звук,
> `ga_animation.rs` с `MotorTrack`/`slerp`). Нужны скелет, скиннинг,
> клипы, IK. Альтернативы: (а) `Quaternion` + `Vec3` + `Matrix4`
> (классический путь, как в Unity/Unreal), (б) dual quaternion
> (как DQS), (в) PGA3D `Motor` (предлагается).
>
> **Решение (кандидат):** весь риг/анимация/скиннинг — на PGA3D
> `Motor` (unit even versor). `SkeletonAsset`/`Pose`/`AnimationClip`/
> `Skinning` — на `Motor`/`Rotor`. `Mat4` — только на границе GPU
> (`Motor → Mat4`) и в импортёре (FBX `mat4` → `Motor`).
> LBS — дефолт; motor-blend (DQS-эквивалент) — опциональный режим
> на том же `Motor`.
>
> **Обоснование:**
> - `Motor` ≅ dual quaternion (8 чисел) + `log`/`exp` для geodesic
>   `slerp` (§4.2) + sandwich для точек/направлений — без второго
>   math path, в духе «GA как единый аппарат» (§6).
> - Motor-blend = DQS без смены типа (тот же `Motor`), с sign
>   alignment (§1.3) — candy-wrapper решается без нового алгебраического
>   объекта.
> - `MotorTrack` уже есть (`ga_animation.rs`) — решение продолжает
>   существующий код, а не вводит параллельный.
> - `Motor → Mat4` — один конвертер на границе, легко тестировать
>   (CPU-эталон == GPU, §7).
>
> **Последствия:**
> - Плюс: один math path, детерминизм, headless-тесты, переиспользование
>   `Motor::slerp`/`apply_point`/`transform_direction`.
> - Минус: `Motor` не представляет scale/shear (§1.3) — scale на
>   суставах запрещён/baked (Q5); motor-blend на GPU дороже LBS
>   (T-084); команда должна знать PGA3D (доки + golden-тесты).
> - Риск: производительность `Motor` product vs `mat4` — митигация:
>   бенчмарк в T-071/T-072 (ожидается: product ≈ `mat4`, point apply
>   чуть дороже, но выигрыш в памяти 8 vs 16 float и стабильности).
>
> **Альтернативы (отвергнуты как дефолт):**
> - (а) Quaternion+Vec3+Matrix4: второй math path, дублирование
>   `slerp`/`sandwich`, нарушение «GA как единый аппарат».
> - (б) Dual quaternion как отдельный тип: изоморфен `Motor`, но без
>   `log`/`exp` для моторов и без sandwich для направлений — лишний тип.
>
> **Критерий принятия:** ADR принят, если T-070/T-071 golden-тесты
> зелёные и бенчмарк `Motor` vs `mat4` не показывает >2× регрессии
> на скиннинге 10k вершин (CPU-эталон).

---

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
| **Slerp / nlerp** | Geodesic / normalized lerp моторов (§4.2). |
| **KTime** | FBX время: `46186158000` тиков/сек. |
| **Cluster** | FBX: веса сустава на вершины (`Indexes`/`Weights`). |
| **Take** | FBX: `AnimationStack` = один клип. |
| **Root motion** | Движение персонажа из анимации (in-place vs delta). |
| **Socket** | Именованная точка на скелете (`hand_r`, `head`). |
| **Bone palette** | GPU массив skinning-матриц (`uBone[64]`). |

---

## Приложение B. Источники

- Blender Foundation, *FBX Binary File Format Specification* (2013) —
  заголовок, Node Record, property types, zlib-массивы.
- lo48576/fbx-docs (fbx7400) — `Objects`/`Connections`, `Deformer (Skin)`/
  `Cluster` (`Indexes`/`Weights`/`Transform`/`TransformLink`),
  `Model (LimbNode)`, `Pose (BindPose)`, `AnimationStack`/`Layer`/
  `CurveNode`/`Curve`, `Geometry (Shape)`/`BlendShapeChannel`.
- Autodesk FBX SDK docs: `KFbxCluster` (`Transform`/`TransformLink`/
  `TransformAssociateModel`, `eNORMALIZE`/`eADDITIVE`), `FbxNode`
  (`Lcl Translation`/`Rotation`/`Scaling`, `EvaluateGlobalTransform`),
  `KTime` (`KTIME_ONE_SECOND = 46186158000`), `GlobalSettings`
  (`UnitScaleFactor`, оси).
- Blender `io_scene_fbx` (`fbx_utils.py`): `FBX_KTIME = 46186158000`,
  `UnitScaleFactor` (1 = см, 100 = м), оси.
- Khronos glTF 2.0 Specification: `skins` (`joints`, `inverseBindMatrices`,
  `skeleton`), `JOINTS_0`/`WEIGHTS_0`, `animations` (`channels`/`samplers`,
  `LINEAR`/`STEP`/`CUBICSPLINE`), формула `jointMatrix`.
- Kavan et al., *Dual Quaternion Skinning* (2007); Disney,
  *Enhanced Dual Quaternion Skinning for Production* (SIGGRAPH 2013) —
  DQS vs LBS, candy-wrapper, bulging, LBS-гибриды.
- Klein (Jeremy Ong), *Basic Skeletal Animation with Geometric Algebra* —
  `joint { inv_bind_pose, parent_offset, group_size }`, FK, `nlerp`/
  `slerp` через `log`/`exp` моторов, sandwich-оптимизация.
- PGA3D motor interpolation (ganja.js / Klein): `Motor = s + B + I·t`,
  `slerp = exp(t·log(b·~a))·a`, `nlerp = normalize((1−t)·a + t·b)`.
- assimp issue #775 (FBX units): FBX в см, `unitSize = UnitScaleFactor/100`.
- oxideav-fbx (Rust FBX decoder): Deformer/Skin/Cluster → Skeleton/Skin,
  AnimationStack → Animation, KTime i64-exact, `Transform·TransformLink`
  identity-check, BindPose fallback.

---

## Приложение C. Чеклист приёмки документа

- [x] 8 разделов по ТЗ (риг/скиннинг/веса; FBX 7.x + glTF; runtime;
  клипы/слои/state machines/root motion/сжатие; IK/FABRIK/look-at/spring;
  ограничения 3Tone; план T-070.. с критериями и анти-«игрушечными»;
  открытые вопросы + ADR-кандидат).
- [x] Формулы, структуры данных, псевдокод (FK, LBS, motor-blend,
  sign alignment, slerp/nlerp, two-bone, CCD, look-at, root motion).
- [x] FBX: Deformer/Skin/Cluster/LimbNode, Transform/TransformLink,
  Indexes/Weights, AnimationStack/Layer/CurveNode/Curve, Lcl TRS,
  RotationOrder, KTime/сек, UnitScaleFactor, оси, BakeAnimation.
- [x] glTF: skins/joints/inverseBindMatrices, animations/samplers/channels.
- [x] OBJ: без скелета (не подходит для персонажей).
- [x] `cat.fbx`: отмечено как статический меш без Deformer/Skin/Animation
  (Model scale=100, Material, 4 Texture/Video embedded PNG); скелет —
  на будущих фикстурах (T-062b+, §7.3).
- [x] Runtime: SkeletonAsset/Pose/CPU+GPU skinning, bone palette,
  GLSL 120/330, Renderable/MeshAsset, кэши, детерминизм, тесты.
- [x] Клипы/слои/маски/additive, blend trees, state machines/crossfade,
  root motion, retargeting/sockets, сжатие, fixed step/пауза/скорость.
- [x] IK: two-bone, FABRIK/CCD с лимитами, look-at, spring, blend с keyframe.
- [x] Ограничения: zero-deps, MSRV 1.70, unsafe только platform_*,
  real-time safe, типизированные ошибки, свой json.rs, GA единый,
  headless-тесты.
- [x] План T-070..T-095 с зависимостями/объёмом/приёмкой/анти-критериями/
  рисками; DEMO-003 минимум (§7.2); T-062b+ (§7.3).
- [x] Открытые вопросы (Q1..Q10) + рекомендации + ADR-кандидат (PGA3D).
- [x] Код не изменён; результат — только этот markdown в ветке и PR.
