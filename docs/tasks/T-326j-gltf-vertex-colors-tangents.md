# T-326j — INTERCHANGE-001j: glTF COLOR_0 (vertex colors) + TANGENT в MeshAsset (импорт/экспорт/round-trip)

Контекст: CJM-скоркарта: импорт/ассеты — прореха «glTF vertex colors/tangents»
(interchange production-уровня). `gltf.rs` (T-326a..h, 109 тестов) уже
поддерживает POSITION/NORMAL/TEXCOORD_0/индексы/материалы/текстуры/PBR/skins/
animations/morph/scenes/cameras; `assets.rs` (`MeshAsset`: vertices/indices,
private normals, 3MSH v3). Нет vertex colors (`COLOR_0`) и базовых тангентов
(`TANGENT` геометрии). Нужно additive расширить `MeshAsset` и glTF
импорт/экспорт (zero-deps, лимиты, typed ошибки, тесты, round-trip .gltf/.glb).

## Файлы (только эти)
- `3tone/rust/src/gltf.rs`
- `3tone/rust/src/assets.rs`
Без правок других rust/src (render.rs/shader.rs/platform_gl.rs/headless.rs —
T-333b; particles.rs готов; physics.rs — T-325f; material_graph.rs —
T-338b4; cuda_grade.rs+lib.rs — T-322d; audio*/platform_wasapi/main.rs —
T-320i; examples/editor/*), docs, git. Не ломать существующий API/3MSH
v2/v3 чтение/тесты assets/gltf.

## Задача
1. Изучить `assets.rs` (`Vertex3`, `MeshAsset`: конструкторы/with_normals/
   getters/3MSH encode/decode/v3/лимиты/валидация), `gltf.rs` (парсинг
   атрибутов primitive/аксессоров, sparse/normalized, merge вершин, экспорт
   атрибутов/accessors/bufferViews, `from_mesh`/`to_mesh`/limits/тесты).
2. `assets.rs`:
   - Аддитивно: `MeshAsset` получает optional per-vertex `colors:
     Option<Vec<[f32; 4]>>` и `tangents: Option<Vec<[f32; 4]>>` (private с
     getters `colors()`/`tangents()` и builder'ами `with_colors`/`with_tangents`
     по образцу `with_normals`; валидация: длины == vertices.len(), все
     компоненты finite, color в 0..=1? (validate: finite; clamp/require
     0..=1 — задокументируй; glTF COLOR_0 может быть >1? обычно 0..=1;
     выбери строгую проверку 0..=1 с typed ошибкой), tangent xyz не нулевой?
     (нормализация/проверка: finite, длина xyz > epsilon, w в {-1,1}?
     задокументируй: требовать finite и ненулевой xyz, w == ±1 или просто
     ±?; при импорте нормализовать w к ±1? Лучше валидировать w == 1.0 или
     -1.0 в допуске? Реши и задокументируй).
   - 3MSH: сохранить обратную совместимость v2/v3; если добавлять
     colors/tangents в бинарный формат — версия 4 с чтением v2/v3 (без
     colors/tangents) и тестами; либо явно задокументировать, что 3MSH v3
     хранит только vertices/normals/indices, а colors/tangents — runtime
     поля (но тогда round-trip native теряет их — лучше v4). Проверь
     существующие тесты native_asset/3MSH, не ломай их.
     `MeshAsset` литералы/конструкторы во всех местах assets.rs обновить
     (struct literal в других файлах? проверь grep `MeshAsset {` — если
     есть вне разрешённых файлов, используй non-breaking способ или
     сообщи блокер; скорее всего конструкторы new()).
   - Тесты: with_colors/with_tangents ошибки длины/NaN/Inf/диапазоны/нулевой
     tangent; round-trip 3MSH v4 с colors/tangents/normals, чтение старых
     v2/v3, лимиты.
3. `gltf.rs`:
   - Импорт:
     - `COLOR_0`: accessor VEC3 или VEC4, component types FLOAT (5126),
       UNSIGNED_BYTE (5121, normalized true/false), UNSIGNED_SHORT (5123,
       normalized true/false) — нормализация по спеке glTF (ubyte/255, ushort/
       65535; ненормализованные? по спеке normalized flag; для COLOR_0
       требовать normalized для целых или обрабатывать по флагу — задокументируй);
       VEC3 → alpha 1.0; missing COLOR_0 → None; sparse/accessor limits как
       у существующих атрибутов; значения 0..=1 (clamp? validate?); merge
       вершин между примитивами (одно отсутствие COLOR_0 у части примитивов
       → заполнить? по контракту: если COLOR_0 есть не у всех примитивов,
       либо ошибка несогласованности, либо default белый/чёрный — выбери и
       задокументируй, тестируй).
     - `TANGENT`: VEC4 FLOAT, семантика glTF (xyz + w ±1), лимиты/finite;
       merge; частичное отсутствие — аналогично (или ошибка/дефолт).
     - Индексация: COLOR_0/TANGENT aligned с POSITION accessor count.
   - Экспорт:
     - Если у MeshAsset есть colors → писать `COLOR_0` accessor (VEC4 FLOAT
       или VEC3 RGB; выбери и задокументируй; values finite/0..=1) +
       bufferView/accessor/min-max? (min/max обязательны для POSITION; для
       COLOR_0/TANGENT не обязательны, но можно); если нет — атрибут
       отсутствует, прежняя форма документа без изменений (тесты, что
       отсутствие colors/tangents не меняет существующий вывод).
     - tangents → `TANGENT` VEC4 FLOAT accessor; отсутствие — не пишется.
     - `from_mesh`/round-trip: MeshAsset→GltfAsset→.gltf/.glb→GltfAsset→
       MeshAsset сохраняет colors/tangents (в разумном допуске f32; ubyte/
       ushort квантование при импорте — тестируй known values).
   - Тесты: импорт COLOR_0 VEC3/VEC4 float, ubyte normalized, ushort
     normalized; TANGENT; round-trip .gltf/.glb с colors+tangents+normals;
     отсутствие атрибутов — прежний вывод; ошибки: неверный componentType/
     type/длина/count/NaN/Inf/out-of-range/normalized=false (если
     запрещаешь)/лимит accessor/смешанное наличие; sparse? если COLOR_0/
     TANGENT sparse — поддержать или typed Unsupported (задокументируй);
     существующие 109 тестов gltf зелёные.
   - `rustfmt` по файлам, clippy по файлам, MSRV 1.70, zero-deps, safe Rust,
     без unwrap/expect/panic/TODO/новых allow в production-коде.
4. Проверки: `cargo test --lib gltf::`, `cargo test --lib assets::`,
   `cargo check`, rustfmt, clippy; если общий crate ломается чужими WIP —
   изолированная копия и фактический вывод; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (шейдерный normal mapping/вывод
цветов в GL — следующая задача T-323f). Без коммитов/push.
