# T-326g — INTERCHANGE-001g: glTF node.mesh/skin ссылки и несколько сцен

Контекст: `gltf.rs` (T-326a..f, 100 тестов) экспортирует/импортирует nodes/
skins/animations/morph, но `GltfNode` не хранит `mesh`/`skin` (узлы не
привязаны к мешам/скинам) и сцены ограничены одной; при экспорте
авторские nodes не сохраняют привязки. Нужно аддитивно добавить полные
ссылки узлов и сцены (round-trip, валидация, лимиты).

## Файлы (только этот)
- `3tone/rust/src/gltf.rs`
Без правок lib.rs/других rust/src (editor — T-338c4; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; main/plugin/
script_runtime — T-331b; PBR — T-323e), docs, git.

## Задача
1. `GltfNode` аддитивно: `mesh: Option<usize>`, `skin: Option<usize>` (и
   `camera`? опционально, если просто документировать неподдерживаемое);
   парсинг `node.mesh`/`node.skin` с валидацией индексов (mesh <
   meshes.len(), skin < skins.len(); skin без mesh допустим? по спецификации
   node.skin требует mesh — проверь/задокументируй), экспорт ссылок при
   авторских nodes (и валидация, что mesh/skin индексы валидны; если
   asset.nodes пуст — прежнее поведение).
2. Сцены: аддитивно `GltfScene { name: Option<String>, roots: Vec<usize>,
   }`, `GltfAsset::scenes: Vec<GltfScene>` (или аккуратно синхронизировать
   с существующими scene_count/default_scene; обновить литералы/тесты в
   gltf.rs); импорт `scenes[]` (name/nodes roots, валидация индексов узлов,
   корней без родителей/дубликатов, лимит `max_scenes`), экспорт всех сцен
   и `scene` (default_scene); если сцены не заданы — прежнее поведение
   (одна сцена из корней/мешей); round-trip import→export→import сохраняет
   scenes/roots/name/mesh/skin привязки.
3. Валидация/ошибки/лимиты: неверные индексы node.mesh/skin/scene roots,
   дубликаты корней, NaN/трансформы как раньше, лимиты counts/bytes,
   typed GltfError; `GltfAsset` def/constructor обновить (все места в
   gltf.rs); `from_mesh` заполняет scenes/nodes корректно.
4. Тесты: node.mesh/skin import/export/round-trip (.gltf/.glb), skin без
   mesh/невалидные индексы, multi-scene (2 сцены с разными roots/именами),
   default scene, ошибки/лимиты, существующие 100 тестов зелёные.
5. Проверки: `cargo test --lib gltf::`, `cargo check`, `rustfmt --edition
   2021 src\gltf.rs`, clippy по gltf.rs; полные гейты не запускать.
   Zero-deps, MSRV 1.70, safe Rust, без unwrap/expect/TODO/новых allow в
   production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
