# T-326f — INTERCHANGE-001f: glTF sparse accessors + morph targets

Контекст: `gltf.rs` импортирует/экспортирует геометрию/материалы/текстуры/
nodes/skins/animations (89 тестов), но sparse accessors и morph targets
(`primitive.targets`, `mesh.weights`) отвергаются/игнорируются. Нужно
аддитивно поддержать оба (zero-deps, лимиты, typed-ошибки, round-trip).

## Файлы (только этот)
- `3tone/rust/src/gltf.rs`
Без правок lib.rs/других rust/src (editor — T-338c2; replay.rs+main.rs —
T-330b), docs, git.

## Задача
1. Sparse accessors:
   - Поддержать `accessor.sparse` (count, indices bufferView/byteOffset/
     componentType u8/u16/u32, values bufferView/byteOffset) поверх base
     accessor (или без base? по спец: base optional; если нет — нули):
     применить замены индексов/значений с проверками count/границ/
     возрастания/дубликатов индексов (по спец — строго возрастающие),
     нормализации для normalized, finite/NaN, лимитов (sparse count <=
     accessor count, buffer bounds, limits); typed ошибки; работает для
     POSITION/NORMAL/UV/indices/IBM/animations и т.д. через общий ридер.
   - Тесты: base+sparse (VEC3 float, SCALAR uint indices), sparse без base
     (нули), normalized sparse, duplicate/out-of-range/unsorted/overflow/
     truncated/limits → ошибки; интеграция в mesh import (вершины изменены).
2. Morph targets:
   - Аддитивные типы: `GltfMorphTarget { positions: Vec<[f32;3]> (delta),
     normals: Option<Vec<[f32;3]>>, tangents: Option<Vec<[f32;4]>> }`;
     в `GltfAsset` аддитивно `morph_targets: Vec<Vec<GltfMorphTarget>>`
     (по mesh: targets для каждого примитива? Если primitive несколько —
     задокументируй: targets ассоциируются с mesh index / primitive range;
     простой контракт: один список на mesh index, targets применяются к
     вершинам mesh; проверить count == vertex_count, finite, лимиты
     `max_morph_targets`/`max_morph_values`).
   - Импорт `primitive.targets` (POSITION/NORMAL/TANGENT accessors, VEC3/
     VEC4, deltas, count == primitive vertex count; несколько primitives —
     конкатенация/проверка согласованности), `mesh.weights` (default weights
     по targets count, 0..1 finite) опционально в `GltfAsset`
     (`morph_weights: Vec<Vec<f32>>` или в структуре); валидация/лимиты/
     ошибки.
   - Экспорт: если `morph_targets` не пуст — записать `primitive.targets`
     (POSITION/NORMAL/TANGENT accessors в буфере, VEC3/VEC4) и `weights`;
     round-trip import→export→import сохраняет дельты/веса; валидировать
     dimensions/limits/NaN; ошибки typed.
   - Тесты: morph targets import (2 targets, позиции/нормали/веса),
     export→import round-trip .gltf/.glb, невалидные counts/NaN/limits/
     лишние аттрибуты, отсутствие targets — прежние 89 тестов зелёные.
3. Проверки: `cargo test --lib gltf::`, `cargo test --lib image::`,
   `cargo check`, `rustfmt --edition 2021 src\gltf.rs`, clippy по gltf.rs;
   полные гейты не запускать. Zero-deps, MSRV 1.70, safe Rust, без
   unwrap/expect/TODO/новых allow в production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
