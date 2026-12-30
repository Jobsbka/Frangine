# ADR-014 — Анимация и риг на PGA3D-моторах

Статус: принято в части принципов (30.12.2026); открытые вопросы OQ-01..OQ-07
закрываются в T-070/T-082 до начала активной работы над ригом.
Основание: `docs/ANIMATION_RESEARCH.md` (исследование 30.12.2026: DeepSeek web,
ChatGPT web, Arena Agent, собственная проверка `cat.fbx` и кода), ADR-011,
ADR-013, `ga.rs` (`Motor`/`Pga3d`), `ga_animation.rs` (`MotorTrack`).

## Контекст
3Tone уже использует PGA3D-моторы в сцене, камере, мешах, свете и звуке
(`Motor` — unit even versor: rotation + translation, geometric product /
sandwich, `slerp`). Для DEMO-003 (изометрическая RPG с персонажами) и
полноценного пайплайна FBX/OBJ нужны скелет, скиннинг, клипы, IK. Классический
путь `Quaternion`+`Vec3`+`Matrix4` создал бы второй математический аппарат и
дублирование операций; отдельный тип dual quaternion изоморфен `Motor`, но не
даёт GA sandwich/направлений.

## Решение
1. **Единый матаппарат:** `SkeletonAsset`, `Pose`, skinning, анимационные
   треки, IK/процедурные коррекции выражаются через PGA3D `Motor`/`Rotor`
   (points/directions — `Pga3d`/`apply_point`/`transform_direction`).
   `Vector3`/`Quaternion`/`Matrix4`/`Mat4` — только GPU/файловая/платформенная
   граница; в ядре новый `Quaternion`/`Mat4` math path не вводится.
2. **SkeletonAsset immutable** (topological order, parent `Option<u16>`,
   rest_local/bind_world/inv_bind `Motor`, names/ids, deform/socket flags,
   `JointLimits`, version, лимиты). **Pose** — mutable, preallocated
   (local/world/morph_weights), FK — geometric product без аллокаций/рекурсии.
   Rest pose и bind pose различаются; inverse bind — `Motor` для rigid bind.
3. **Скиннинг:** CPU-эталон поддерживает **PGA-LBS** (взвешенная сумма
   преобразованных точек) и **PGA-DQS / motor-blend** (sign alignment по
   опорному мотору + весовая сумма + проекция на unit-моторы: `||q_r||=1`,
   `⟨q_r,q_d⟩=0`, затем sandwich). Наивное деление 8 коэффициентов или вызов
   `Motor::normalize()` на сырой сумме запрещены: DQS-нормализация реализуется
   в `ga.rs` (`Motor::normalize_unit`/`Motor::blend`) и тестируется против
   независимого dual-quaternion oracle (antipodal, порядок, Study condition,
   twist 180°, 3–4 влияния). LBS — дефолт/совместимость и scale; DQS —
   основной rigid-режим персонажей; режим выбирается на `SkinBinding`.
4. **GPU:** палитра — граница renderer. На первом этапе — LBS matrix palette
   (GLSL 120/330) с проверкой `GL_MAX_VERTEX_UNIFORM_VECTORS` (без хардкода 64
   без проверки; 64 — не архитектурный потолок, расширение UBO/texture),
   skinning в model/actor space (`u_model` один раз), CPU fallback. Целевой
   путь персонажей — **Motor/DQ palette** (real+dual `vec4` на сустав, GLSL
   120 uniform arrays/GLSL 330 UBO), PGA-DQS на GPU с CPU/GPU parity тестами
   (`1e-4`). Один и тот же `SkeletonAsset` переиспользуется инстансами.
5. **FBX-импорт — двухстадийный:** (а) FBX evaluation (Model hierarchy,
   `Lcl T/R/S`, `RotationOrder` — все 6 порядков, `PreRotation`/`PostRotation`/
   pivots/`InheritType`/`Geometric*` — поддержать или типизированно
   отклонять/предупреждать, не игнорировать молча; `UnitScaleFactor` ×
   `Lcl Scaling`; оси; `KTime=46186158000` i64); (б) canonicalization в
   канон 3Tone (RH, +Y up, −Z forward, метры, UV top-left, CCW) через GA.
   `Transform` = global bind mesh-узла, `TransformLink` = global bind сустава;
   `inv_bind = TransformLink⁻¹ · Transform` в mesh-local (или допустимое
   документированное эквивалентное пространство); проверка bind-позы —
   `W_rest · inv_bind ≈ I`, а не `Transform·TransformLink⁻¹ ≈ I`.
   Cluster `Indexes/Weights` — по control points с маппингом CP → выходные
   вершины (UV-разрезы наследуют веса); top-4 + перенормировка + `ImportReport`.
   `cat.fbx` — статический меш без скелета/анимаций (только mesh/material
   регрессия); для рига нужны синтетические фикстуры.
6. **Анимация:** `AnimationClip` с типизированными треками (rotor/motor/
   translation/scale/morph), step/linear/slerp/nlerp (cubic — по мере
   необходимости), loop modes, `AnimationPlayer` с явным временем/тиками,
   fixed step 60 Гц, pause/speed, без `Instant::now()`/аллокаций в sample;
   слои/маски/additive, blend 1D, state machine с crossfade, events ring
   buffer, root motion (in-place/delta), sockets. Существующий `Motor::slerp`
   (shortest-arc quaternion-совместимость + линейный перенос) не переписывается
   молча; явные `Motor::nlerp`/`sclerp`/`Rotor` slerp — T-082 (OQ-02).
7. **IK/процедурно:** two-bone analytic IK (закон косинусов, pole vector,
   soft IK), joint limits (swing-twist), look-at/aim с clamp, spring/
   secondary motion (fixed-step), override/blend с keyframe — всё на PGA3D;
   фиксированные итерации/бюджет, без NaN/паник.
8. **Ограничения:** zero-deps (только std), MSRV 1.70/edition 2021, `unsafe`
   только в `platform_*.rs`, real-time safe (без аллокаций/локов/паник в
   кадре), типизированные ошибки (`Display+Error`), свой `json.rs`,
   детерминизм и headless-тесты без GPU, версионированные ассеты/лимиты.
   Scale/shear на суставах: на первом этапе запрет + bake/предупреждение
   (Motor не представляет non-rigid); отдельный `SkinTransform`/affine — по
   будущему ADR (OQ-03).

## Последствия
- Плюс: один math path, переиспользование `Motor`/`Pga3d`/`MotorTrack`,
  DQS без нового типа, детерминизм/headless-тестируемость, CPU/GPU parity.
- Минус/риск: `Motor` не представляет scale/shear (OQ-03); GPU DQS требует
  отдельного шейдерного ядра и строгого layout (T-076); текущий `Motor::slerp`
  — не screw-geodesic (OQ-02/T-082); производительность `Motor` vs `mat4` —
  замерить в T-072/T-074 (критерий: без >2× регрессии CPU-эталона на 10k
  вершин; GPU — по frame time).
- Альтернативы отвергнуты: (а) Quaternion+Vec3+Matrix4 в ядре — второй math
  path; (б) отдельный тип dual quaternion — изоморфен `Motor` без GA sandwich;
  (в) CPU-only skinning — не тянет несколько персонажей/толпу.

## Связанные задачи
T-062b..g (FBX semantic extraction), T-070 (контракт + нормализация моторов),
T-071 (`skeleton.rs`), T-072 (`skinning.rs` CPU LBS+DQS), T-073 (клипы/player),
T-074 (GPU LBS), T-075 (контроллер/слои/события/root motion), T-076 (GPU
Motor/DQ palette), T-077 (morph), T-078 (IK/процедурно), T-079 (FABRIK/CCD),
T-080 (retargeting/сжатие), T-081 (hardening), T-082 (`ga_animation` эволюция).
Полный разбор/формулы/источники — `docs/ANIMATION_RESEARCH.md`.
