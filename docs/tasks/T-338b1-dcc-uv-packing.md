# T-338b1 — GA-DCC-002a: UV-проекции, валидация и упаковка островов (в ga_dcc.rs)

Контекст: T-338a1/a2 сделали `ga_dcc.rs` (DccDocument/EditableMesh/OGON)
и workspace «Модель». Для GA-DCC (T-338b) нужны UV-инструменты:
проекции planar/box/cylindrical/spherical, проверка UV-раскладки и
детерминированная упаковка UV-островов/прямоугольников в атлас.
`mesh_edit.rs` хранит `uv: [f32;2]` на вершине и команды SetVertexUv/
TransformUvs/SetUvSeam; не дублировать топологию.

## Файлы (только этот)
- `3tone/rust/src/ga_dcc.rs`
Без правок lib.rs (занят T-330a), других rust/src, editor, docs, git.
(Другие агенты: `locale.rs` — T-327a; `replay.rs`+lib.rs — T-330a.)

## Задача
1. В `ga_dcc.rs` (публичные типы/функции, docs-комментарии, typed DccError
   или новый `UvError` с Display/Error — можно расширить DccError
   аддитивно):
   - `UvProjection` (Planar { axis: UvAxis }, Box, Cylindrical { axis },
     Spherical { axis }) + `UvAxis` (X/Y/Z) + `UvProjectionOptions { scale:
     f32, offset: [f32;2], wrap: bool }` с валидацией finite/scale>0/limits.
   - `DccDocument::project_uvs(&mut self, projection, options) ->
     Result<UvProjectionReport, DccError>`: транзакционно (clone/validate/
     commit; ошибка не мутирует документ), пересчитывает UV всех вершин по
     текущим позициям: planar — проекция координат на плоскость, box — по
     доминирующей нормали грани/вершины (или нормали вершины/фолбэк),
     cylindrical — угол/высота с wrap, spherical — азимут/полярный угол;
     нормировка/масштаб/offset; NaN/Inf/вырожденные (нулевой extent) —
     детерминированный fallback или typed ошибка (задокументируй); отчёт
     (`UvProjectionReport`: vertex_count, min/max U/V, degenerate_faces?).
   - `UvRect { min:[f32;2], max:[f32;2] }` (или `UvIsland { rect, id }`) +
     `UvPackingOptions { atlas_size:[u32;2]? padding: f32, padding_fraction?,
     max_rects }` + `pack_uv_rects(rects: &[UvRect], options) ->
     Result<UvPackingReport, DccError>`: детерминированная упаковка
     (например shelf/skyline/bin-packing с сортировкой по высоте/ширине и
     стабильным tie-break), возвращает позиции/масштаб (fit) или ошибку
     `LimitExceeded`/`DoesNotFit` если не помещается; проверка NaN/Inf/
     отрицательных/перекрытий/границ; лимиты рект.
   - `validate_uv_document(&DccDocument, tolerance: f32) ->
     Result<UvValidationReport, DccError>`: проверка finite/ranges,
     UV-degenerate faces (площадь в UV ~0), out-of-[0,1]/bounds count,
     duplicate/overlapping bounding boxes (если просто) — отчёт со
     счётчиками/флагами; ошибки на NaN/Inf/negative tolerance.
   - Тесты: проекции на Box/Plane/Cylinder/UvSphere/Torus (UV finite,
     ожидаемые диапазоны/углы, wrap), offset/scale, транзакционность при
     ошибках (документ не изменился), детерминизм; упаковка (пустой список,
     один/много ректов, padding, не помещается, сортировка/tie-break,
     детерминизм, предельные размеры/NaN/лимиты); validate_uv (валидный/
     вырожденный/вне диапазона); OGON round-trip после project_uvs.
     Без unwrap/expect/panic/TODO/новых allow в production-коде; zero-deps;
     MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib ga_dcc::`, `cargo check`, `rustfmt
   --edition 2021 src\ga_dcc.rs`, clippy по ga_dcc.rs при возможности;
   полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
