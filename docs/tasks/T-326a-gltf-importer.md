# T-326a — INTERCHANGE-001a: glTF 2.0 importer (ядро, zero-deps)

Контекст: по `docs/ROLES_CJM_GAPS.md` (T-326 P0/P1) нет импорта glTF 2.0
(мейнстрим-формат обмена). Нужен production-grade импортёр в новом модуле
на существующих `json.rs`/`assets.rs`/`native_asset.rs`, без зависимостей.
Экспорт/материалы-текстуры/анимация — отдельные задачи (T-326b+).

## Файлы (только эти)
- `3tone/rust/src/gltf.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod gltf;`)
Без правок других rust/src, editor, docs, git. (Другие агенты правят
`navgrid.rs`, `asset_pipeline.rs`, `ga_dcc.rs`, `pack.rs`, `ui_dock.rs`,
`ga_backend/lower.rs` — не трогать.)

## Задача
1. `gltf.rs`:
   - Типы: `GltfAsset` (meshes: Vec<MeshAsset>, materials: Vec<GltfMaterial>
     {name, base_color_factor: [f32;4], double_sided, alpha_mode}, nodes/
     scene summary? опционально, asset generator/version), `GltfError`
     typed (`Display`/`Error`: Json, InvalidGltf, UnsupportedVersion,
     MissingBuffer/PathEscape/ExternalFile, Base64, AccessorOutOfBounds/
     InvalidAccessor, UnsupportedPrimitiveMode/ComponentType, TooLarge/
     LimitExceeded, NonFinite, etc.), лимиты (файл, буферы, вершины, индексы,
     meshes/materials, глубина/размер строк).
   - Парсинг `.gltf` (JSON через `crate::json`) и `.glb` (magic `glTF`,
     version 2, chunk JSON `JSON` + optional `BIN\0`; валидация длин/вырав-
     нивания/лимитов, без паник на битом файле).
   - `asset.version == "2.0"` (иначе typed UnsupportedVersion); buffers:
     `uri` data:application/octet-stream;base64,... (свой base64 decode или
     существующий — проверить; без новых зависимостей) или внешний файл
     относительно .gltf с защитой от path traversal (`..`/absolute/слишком
     большой; для .glb без URI используется BIN chunk); buffer.byteLength
     проверяется; буферы ограничены лимитом.
   - bufferViews/accessors: componentType 5120/5121/5122/5123/5125/5126,
     type SCALAR/VEC2/VEC3/VEC4, count/byteOffset/byteStride (interleaved
     поддерживается), normalized для integer accessor->float; проверки
     границ/переполнений/NaN/Inf (отказ или валидация по контракту —
     зафиксируй), лимиты.
   - meshes/primitives: mode TRIANGLES(4) обязательно, TRIANGLE_STRIP(5)/
     TRIANGLE_FAN(6) можно конвертировать или typed UnsupportedPrimitiveMode
     (задокументируй); attributes POSITION (обязательно), NORMAL (опционально
     — вычислять/или дефолт), TEXCOORD_0 (опционально), indices (u8/u16/u32;
     без индексов — последовательные); собрать `MeshAsset` (валидировать
     через существующий API; индексы в диапазоне, finite positions, лимиты);
     несколько primitives в одном mesh: объединить или несколько MeshAsset
     (зафиксируй и покрой тестами); materials (name/baseColorFactor/
     alphaMode/doubleSided) и привязка primitive.material → material index
     (если хранится в MeshAsset? если нет — вернуть материалы и индексы в
     GltfAsset/отчёт).
   - Публичные функции: `parse_gltf_json(text, external_loader?)` /
     `load_gltf_bytes(bytes, base_dir)` / `load_gltf_file(path)` (удобный
     API; для внешних .bin — безопасный loader в base_dir с лимитами);
     детерминированный порядок; строгие проверки без unwrap/expect/panic/
     TODO/новых allow.
   - Тесты: сгенерировать минимальный .gltf (base64 buffer) и .glb (JSON +
     BIN chunk) с треугольником/квадом/двумя primitives/индексами u16/u32/
     interleaved stride/normalized colors?; проверить вершины/индексы/UV/
     нормали/материалы; ошибки: битый JSON/GLB magic/version/chunk length,
     unsupported asset.version/mode/componentType, accessor out of bounds,
     buffer too short, path traversal `../x.bin`/absolute, base64 invalid,
     лимиты, NaN/Inf, пустой mesh/0 вершин, missing POSITION; детерминизм
     повторного парсинга; без обращения к сети; temp-файлы (если нужны)
     чистить.
2. Проверки: `cargo test --lib gltf::`, `cargo test --lib json::` (не
   обязательно), `cargo check`, `rustfmt --edition 2021 src\gltf.rs
   src\lib.rs`, clippy по своим файлам при возможности; полные гейты не
   запускать. Zero-deps, MSRV 1.70, safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
