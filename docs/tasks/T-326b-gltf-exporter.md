# T-326b — INTERCHANGE-001b: glTF 2.0 exporter core (.gltf/.glb)

Контекст: T-326a реализовал импорт glTF 2.0 в `gltf.rs` (`GltfAsset`,
`parse_gltf_json*`, `load_gltf_bytes*`, `GltfLimits`, `GltfError`, 41 тест).
Нужен симметричный экспорт для обмена с внешними инструментами (мост, не
основной пайплайн): `.gltf` (JSON + embedded base64 или внешний .bin?) и
`.glb` (JSON + BIN chunk), zero-deps, детерминированный.

## Файлы (только этот)
- `3tone/rust/src/gltf.rs`
Без правок lib.rs (занят T-324b), других rust/src, editor, docs, git.

## Задача
1. В `gltf.rs` добавить экспорт:
   - `export_gltf_json(asset: &GltfAsset) -> Result<String, GltfError>` /
     `export_gltf_json_with_limits(asset, &GltfLimits)` — валидный glTF 2.0:
     asset.version "2.0", scene/nodes/scenes (простые узлы для meshes или
     один node на mesh), meshes/primitives с POSITION/NORMAL/TEXCOORD_0
     (если есть), indices, materials (name/baseColorFactor/doubleSided/
     alphaMode по GltfMaterial/GltfAsset), buffers (embedded base64 data URI
     `data:application/octet-stream;base64,...` по умолчанию; буферы
     выровнены по 4 байта с padding), bufferViews (target 34962/34963),
     accessors (min/max для POSITION обязательны по спецификации, component
     types/type/count/byteOffset), JSON строго через `crate::json` (или
     сериализация JSON вручную детерминированная, с корректным escaping;
     лучше использовать существующий json writer, если есть, иначе строгий
     ручной с тестами на кавычки/юникод; порядок ключей детерминированный).
   - `export_glb(asset: &GltfAsset) -> Result<Vec<u8>, GltfError>` /
     `export_glb_with_limits` — GLB v2: header magic `glTF`, version 2,
     total length; JSON chunk (type 0x4E4F534A) padded пробелами до 4;
     BIN chunk (type 0x004E4942) padded нулями до 4; детерминированные
     байты; валидация лимитов (`GltfLimits`) и размеров/переполнений.
   - Экспорт из `MeshAsset`/`NativeAsset`? Если просто и безопасно: helper
     `GltfAsset::from_mesh(mesh: &MeshAsset, name: &str)` (или
     `export_mesh_gltf_*`) — иначе оставить только `GltfAsset` (импорт →
     экспорт round-trip) и задокументировать.
   - Валидация: пустой asset/meshes? (можно экспортировать пустой? решить и
     покрыть), вершины/индексы в диапазоне, finite coordinates (NaN/Inf →
     typed NonFinite), material indices/primitives ranges корректны, лимиты
     файла/буферов/мешей/вершин/строк; ошибки типизированные, без паник/
     unwrap/expect/TODO; без новых `#[allow]`.
   - Тесты: round-trip `export_gltf_json` → `parse_gltf_json` (позиции/UV/
     нормали/индексы/материалы/имена/primitive_ranges совпадают, в пределах
     float допуска/точно); `export_glb` → `load_gltf_bytes` round-trip;
     детерминизм повторного экспорта байт-в-байт; 4-байтное выравнивание
     JSON/BIN; embedded base64 буфер декодируется импортёром; материалы
     (alphaMode/doubleSided/baseColorFactor) сохраняются; без NORMAL/UV
     (если importer требует? проверить контракт) — корректные opциональные
     accessors или fallback; ошибки: NaN/Inf, слишком большой mesh/лимиты,
     невалидные индексы/material; JSON escaping имён с кавычками/юникодом;
     внешний .bin не требуется (только embedded) — задокументировать.
2. Проверки: `cargo test --lib gltf::`, `cargo check` (ошибки только чужие —
   сообщить), `rustfmt --edition 2021 src\gltf.rs`, clippy по gltf.rs при
   возможности; полные гейты не запускать. Zero-deps, MSRV 1.70, safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
