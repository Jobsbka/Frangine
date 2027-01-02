# T-326d — INTERCHANGE-001d: glTF 2.0 skins/nodes/animations (data model + clip conversion)

Контекст: `gltf.rs` импортирует/экспортирует геометрию, материалы и текстуры
(62 теста), но `nodes` дают только summary (без иерархии/трансформов), а
`skins`/`animations` не читаются. Нужно расширить glTF-импортёр
иерархией узлов, skin-данными и анимациями + конвертацией в `AnimationClip`
(для риггинга/анимации персонажей; zero-deps, лимиты, typed-ошибки).

## Файлы (только этот)
- `3tone/rust/src/gltf.rs`
Без правок lib.rs (T-338b2 активен), других rust/src (editor — T-318b;
ragdoll.rs — T-325c), docs, git.

## Задача
1. Узлы/иерархия (`nodes`):
   - парсить `nodes` (name, children, matrix или translation/rotation/scale
     TRS; default identity), `scenes` roots/scene index; валидация: children
     индексы, отсутствие циклов/дубликатов родителей, matrix/TRS finite,
     ровно один из matrix/TRS (или приоритет matrix — задокументируй),
     лимиты глубины/числа узлов/трансформов; вычислить world-матрицы
     (f64/f32 с проверками) в детерминированном порядке (DFS parent-before-
     child) или helper `node_world_transforms`.
   - Аддитивные типы `GltfNode { name, children, parent, transform? }` в
     `GltfAsset` (обновить литералы/тесты в gltf.rs); существующие
     node_count/scene_count/default_scene сохранить/синхронизировать.
2. Skin (`skins`):
   - `GltfSkin { name, joints: Vec<usize> (node indices), skeleton:
     Option<usize>, inverse_bind_matrices: Vec<[[f32;4];4]> (из accessor
     MAT4 или identity если отсутствует), }`; валидация: joints индексы
     nodes, count == inverseBindMatrices count (если задан), accessor
     MAT4/finite, лимиты; аддитивно `skins: Vec<GltfSkin>` в `GltfAsset`.
   - Helper `GltfSkin::joint_names(&asset)`/`world_matrices`? опционально.
3. Анимации (`animations`):
   - `GltfAnimation { name, channels: Vec<GltfAnimationChannel> }`,
     `GltfAnimationChannel { target_node: usize, path: GltfAnimationPath
     (Translation/Rotation/Scale), interpolation: GltfInterpolation
     (Linear/Step/CubicSpline?), times: Vec<f32>, values: Vec<f32> (flattened
     vec3/vec4; cubic spline 3×) }`; валидация: sampler/channel индексы,
     input SCALAR times non-decreasing finite (равные допустимы? определи),
     output VEC3/VEC4 count == times*components (cubic 3x), target node/path,
     лимиты (channels/times/values/animations); LINEAR/STEP поддержать;
     CUBICSPLINE — typed Unsupported ИЛИ поддержать (лучше поддержать
     консервативно в конвертации или явно отвергнуть и задокументировать).
   - Аддитивно `animations: Vec<GltfAnimation>` в `GltfAsset`.
   - Конвертация в `AnimationClip`: helper
     `GltfAnimation::to_clip(&self, clip_name: &str, node_to_joint:
     &[Option<u16>], skeleton: Option<&SkeletonAsset>) ->
     Result<AnimationClip, GltfError>` — для LINEAR/STEP строить
     `Track::Motor` (translation/rotation каналы объединить по target node:
     rotation quaternion glTF (x,y,z,w) → `Motor`/Quat; translation →
     Motor translation; интерполяция Quaternion → MotorKey Slerp/Linear/
     Step; времена f64) и `Track::Scalar` (scale по осям? если
     поддерживается Track Scalar target — проверить animation.rs; иначе
     только Motor translation+rotation, scale честно typed Unsupported или
     документированный пропуск); валидация skeleton joint limits; тесты
     round-trip/mоtor values. Если полная конвертация слишком велика для
     инкремента — сделать минимум translation+rotation→MotorKey и
     задокументировать неподдержанное, но НЕ оставлять заглушек.
4. Тесты: node hierarchy world transforms (translation/parent/rotation/scale/
   matrix/empty), skin import (joints/ibm count mismatch/out-of-range/
   non-finite/limit), animation import (times/values/channels/target/path/
   interpolation/limits/errors), to_clip (translation+rotation, Slerp/Linear/
   Step, joint map missing/out-of-range, skeleton validation), экспорт
   (если просто — не ломать экспорт; новые поля при экспорте либо
   сохраняются, либо явно документируется, что экспорт skins/animations не
   поддерживается с typed ошибкой при непустых? главное существующие
   export-тесты зелёные); детерминизм; все 62 старых теста зелёные.
5. Проверки: `cargo test --lib gltf::`, `cargo test --lib animation::`,
   `cargo check`, `rustfmt --edition 2021 src\gltf.rs`, clippy по gltf.rs;
   полные гейты не запускать. Zero-deps, MSRV 1.70, safe Rust, без
   unwrap/expect/TODO/новых allow в production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
