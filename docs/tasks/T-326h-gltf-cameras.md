# T-326h — INTERCHANGE-001h: glTF cameras + node.camera (data model + round-trip)

Контекст: `gltf.rs` (T-326a..g, 105 тестов) импортирует/экспортирует
геометрию/материалы/текстуры/nodes/skins/animations/morph/scenes, но
`node.camera` и `cameras[]` не поддерживаются. Нужно аддитивно добавить
камеры (zero-deps, typed-ошибки, лимиты, round-trip `.gltf`/`.glb`).

## Файлы (только этот)
- `3tone/rust/src/gltf.rs`
Без правок lib.rs/других rust/src (editor — T-325d; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; pack.rs/main.rs —
T-328c; audio_nodes/dsp — T-320e; navgrid.rs — T-324f; material.rs —
T-318d; locale/midi/replay готовы), docs, git.

## Задача
1. Аддитивные типы:
   - `GltfCameraType`/`GltfCamera { name: Option<String>, kind:
     GltfCameraKind }`, `GltfCameraKind::Perspective { yfov: f32,
     aspect_ratio: Option<f32>, znear: f32, zfar: Option<f32> }`,
     `GltfCameraKind::Orthographic { xmag: f32, ymag: f32, znear: f32,
     zfar: f32 }`.
   - `GltfAsset::cameras: Vec<GltfCamera>` (аддитивно; обновить литералы/
     тесты в gltf.rs); `GltfNode::camera: Option<usize>` (аддитивно; ранее
     camera игнорировалась — обновить документацию/тесты).
2. Импорт/валидация:
   - `cameras[]`: type `perspective`/`orthographic` (иначе typed
     Unsupported/InvalidCamera), name/лимит строк; перспектива: yfov >0
     finite (в разумных пределах, напр. (0, PI]), znear >0 finite, zfar
     None или > znear finite, aspect_ratio None или >0 finite; ортограф:
     xmag/ymag >0 finite, znear >0 (или >=0? по спец znear>=0), zfar >
     znear finite; NaN/Inf/переполнения — typed NonFinite/InvalidCamera.
   - `node.camera`: индекс в cameras (range check), camera не может быть у
     node с mesh? по спец можно? задокументируй (разрешить или запретить);
     экспорт `node.camera` при авторских nodes (и валидация индексов).
   - Лимит `max_cameras` (в GltfLimits/дефолт), `max_string_bytes` для name.
3. Экспорт: `cameras[]` (name/type/fields; optional поля опускать при None
   корректно), `node.camera` ссылки; round-trip `.gltf`/`.glb`;
   `from_mesh` cameras пуст; существующие 105 тестов зелёные (обновить
   ожидания если сериализация/derived поля добавлены).
4. Тесты: perspective (с aspect и без, с zfar и без), orthographic,
   round-trip .gltf/.glb с nodes/camera refs, errors (неизвестный type/
   отсутствующие поля/NaN/отрицательные/znear>=zfar/out-of-range node.
   camera/лимит), отсутствие cameras — прежнее поведение, детерминизм.
   Без unwrap/expect/panic/TODO/новых allow в production-коде; zero-deps;
   MSRV 1.70; safe Rust.
5. Проверки: `cargo test --lib gltf::`, `cargo check`, `rustfmt --edition
   2021 src\gltf.rs`, clippy по gltf.rs; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
