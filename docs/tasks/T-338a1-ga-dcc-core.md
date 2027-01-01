# T-338a1 — GA-DCC-001a: ядро DCC-документа, примитивы и OGON (фундамент GA-Blender)

Контекст: `mesh_edit.rs` уже содержит богатый `EditableMesh` (вершины/рёбра/
грани/UV/материалы/normals/undo, `ExtrudeFaces`/`InsetFaces`/`BevelEdges`/
`LoopCut`/`Weld`/`MergeByDistance`/`Snap`/`RecalcNormals`/`FlipFaces`/
`SplitEdge`/`SplitFace`). Для T-338 (встроенный GA-Blender — утверждённая
фича) не хватает продуктового ядра DCC-документа: примитивов, строгого
OGON-формата документа, документа с историей/валидацией и мостом к
`MeshAsset`/`NativeAsset`. UI-панель будет отдельным инкрементом (T-338a2,
после T-290c).

## Файлы (только эти)
- `3tone/rust/src/ga_dcc.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod ga_dcc;`)
Без правок editor, других rust/src, docs, git. (T-290c работает в
examples/editor/*; T-303g завершён.)

## Задача
1. `ga_dcc.rs` (переиспользовать `mesh_edit::EditableMesh`/`Selection`/
   `MeshEditCommand`, не дублировать топологию):
   - `DccPrimitive` (Box, Plane, Cylinder, UvSphere, Torus) с
     параметрами/лимитами; `build_primitive` → `EditableMesh`:
     детерминированные стабильные ID (с 1, порядок фиксирован), корректные
     квады/триангуляция, UV, нормали, материал слот 0; валидация размеров/
     сегментов/NaN/Inf/нулей/лимитов (`MAX_EDIT_*`), typed `DccError` с
     `Display`/`Error` (RU как в mesh_edit, EN не обязательно — но строки
     осмысленные); проверить `validate_invariants`/`validate_topology`.
   - `DccDocument`: id/name (лимиты/UTF-8), `EditableMesh`, `Selection`,
     версия формата; операции-обёртки (add primitive, apply
     `MeshEditCommand`/batch, validate, stats bounds/centroid/vertex/face/
     edge counts, `to_mesh_asset`, `from_mesh_asset`) с транзакционностью
     (ошибка не оставляет частичных мутаций; при необходимости clone/snapshot
     + restore, лимит размера).
   - OGON-кодек: `to_ogon_string`/`from_ogon_str` (строгий `crate::ogon`,
     `format "3tone.ga.dcc.mesh"`, `schema "1"`, версия; canonical/
     детерминированный вывод), сохраняет вершины (position/uv/normal),
     грани (vertex IDs/material_index), слоты материалов (name/ref),
     selection/meta; лимиты размеров; отказ на JSON (`{`/не OGON),
     неизвестный формат/schema/версию, дубликаты/битые ID, NaN/Inf,
     повтор вершин в грани, отсутствующие поля, превышение лимитов — без
     частичных мутаций; round-trip сохраняет всё (включая stable IDs).
   - Тесты в `ga_dcc.rs`: каждый примитив (counts/closedness/грании/UV/
     нормали/детерминизм/лимиты/ошибки параметров), операции extrude/inset/
     bevel/loop-cut/weld/flip через документ + undo/redo если доступно,
     OGON round-trip/canonical/determinism/JSON-reject/все отказы,
     `to_mesh_asset`/`from_mesh_asset` round-trip, ошибки не мутируют
     документ, лимиты (например усечённые/чрезмерные размеры).
2. Проверки: `cargo test --lib ga_dcc::`, `cargo test --lib mesh_edit::`,
   `cargo check`, `rustfmt --edition 2021 src\ga_dcc.rs src\lib.rs`;
   clippy по своим файлам при возможности (полные гейты не запускать).
   production-grade: без unwrap/expect/TODO/паник в библиотечном коде,
   zero-deps, MSRV 1.70, safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
