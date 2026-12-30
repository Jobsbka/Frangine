# T-062a — Импорт FBX (бинарный 7.x subset): геометрия/нормали/UV/трансформы → MeshAsset

Статус: done (принято 30.12.2026 после ревью и проверки на реальном `cat.fbx`;
полные гейты — в конце смены). Получено: 2026-12-30 13:37 GMT+3. Возвращено:
2026-12-30 13:45 GMT+3 (первый заход 13:43 needs-review, доработка по
`cat.fbx`). Длительность (факт): 8 мин.

## Результат приёмки
- `fbx.rs` (T-062a): строгий бинарный FBX 7.x парсер (magic 23 байта, версии
  7100..=7700, 32/64-битные заголовки узлов <7500/>=7500, null-record 13/25,
  листья без null-record допускаются (end_offset==properties_end), узлы с
  детьми завершаются null-record ровно на end_offset), свойства
  Y/C/I/F/D/L/S/R + массивы f/d/l/i/b (raw/zlib через
  `image::zlib_decompress_limited` с max_output), лимиты: файл 256 MiB,
  глубина 64, узлы 65 536, свойства 1e6 (<=65 536/узел), имя 128 байт, S 1 MiB,
  массив 128 MiB, мешей 64; `R`-блобы (embedded media) проверяются по
  границам и пропускаются без копирования/аллокации.
- Извлечение `Objects/Geometry` (`Mesh`): `Vertices`/`PolygonVertexIndex`
  (отрицательный индекс = -v-1, fan-триангуляция, проверки диапазонов/
  вырожденных/незакрытых), `LayerElementNormal`/`LayerElementUV` с
  ByPolygonVertex/ByControlPoint/ByVertice, Direct/IndexToDirect
  (NormalsIndex/NormalIndex/Index); отсутствие слоёв — без нормалей/[0,0];
  несовместимости -> InvalidGeometry/NonFinite; `Model` Lcl
  Translation/Rotation/Scaling (прямые узлы или Properties70/60) +
  `Connections` `OO` -> метаданные `FbxMesh` (не запекаются; дефолты
  [0]/[0]/[1]); имя из Geometry property с обрезкой по NUL/санитизацией/
  fallback `mesh_<index>`.
- Конверсия через `MeshAsset::new(...).with_normals(...)` +
  `MeshAsset::converted(options)` (T-061 GA).
- `FbxError` (Debug, Display, Error, source для Asset, From<AssetError>) со
  всеми вариантами; `image.rs` — `pub(crate) zlib_decompress_limited`.
- Проверка на реальном `3tone/examples/3d/cat.fbx` (7400, 202 347 404 байт):
  `ok meshes=1` за 9.18 с (debug): name="material", 1 470 774 вершины,
  1 470 774 индекса, нормали есть, UV0 [0.520522, 0.404213], transform
  tr=[0,0,0], rot≈[-4.3e-6,0,0], scale=[100,100,100]; 4 embedded R-блоба
  (85.8+37.6+19.4+16.4 MiB) не ломают парсер и не аллоцируются.
- 29 тестов `fbx::` (синтетический бинарный builder 7400/7500/7100, свойства,
  raw/zlib stored, треугольник/квад/полигон, маппинги нормалей/UV, несколько
  Geometry/Model/Connections, options Z-up/LH/scale/flip_v, все категории
  ошибок/усечений/мутаций/zip-bomb, компактные листья + большой R 2 MiB,
  Display/Error/source, детерминизм); `cargo test --lib` — 675 passed;
  `cargo clippy --lib --tests -- -D warnings` — 0.
- Замечания/риски: реальный FBX имеет Lcl Scaling=100 — потребитель должен
  учитывать `FbxMesh::scale` или задавать `unit_scale` (T-062b/DEMO-003);
  материалы/текстуры (4 embedded PNG в `Video/Content`) пока не
  извлекаются (T-062b); парсер поддерживает только первый слой нормалей/UV и
  маппинги ByPolygonVertex/ByControlPoint/ByVertice; footer не валидируется;
  debug-скорость 9 с на 202 МБ (release быстрее), при необходимости
  оптимизировать позже.
Основание: обратная связь владельца по DEMO-002 (30.12.2026: «fbx\obj…
правильно конвертить с учётом мат. движка»), `docs/DEMOS.md` DEMO-003;
T-061 (`mesh_import.rs`: канонические оси/единицы/UV/winding через GA,
`MeshImportOptions`, `MeshAsset::converted`) — готов. Зависит от T-061/T-032,
`image.rs` (собственный inflate/zlib для сжатых массивов FBX).

## Цель
Новый zero-dependency модуль `3tone/rust/src/fbx.rs`: парсер **бинарного
FBX 7.x** (версии 7100..=7700, 32/64-битные заголовки узлов) и извлечение
геометрии в `MeshAsset` v3 (позиции, нормали, UV, треугольники) с
применением `MeshImportOptions` (T-061: оси/единицы/UV/winding через GA) и
чтением локальных трансформов Model (Lcl Translation/Rotation/Scaling) как
метаданных. ASCII FBX, скелеты/анимации/материалы/текстуры — не-цели
(отдельные T-062b+). Строгая валидация/лимиты, без паник/OOM, тесты на
синтетических бинарных FBX (без внешних файлов).

## Объём (новый `3tone/rust/src/fbx.rs` + строка `pub mod fbx;` в `lib.rs`;
минимально `3tone/rust/src/image.rs` — если нужно открыть `pub(crate)`
обёртку над существующим `zlib_decompress`/inflate с лимитом; другие файлы
не трогать)
1. **Бинарный парсер узлов**:
   - Заголовок: magic `Kaydara FBX Binary  \x00\x1a\x00` (проверить точные
     23 байта; в тестах использовать ту же константу), version u32 LE;
     поддерживаемые версии `7100..=7700` (или `7400..=7500` subset с
     документированным диапазоном; иначе `UnsupportedVersion(u32)`).
   - Узел (7.x): `<7500`: end_offset u32, num_properties u32,
     property_list_len u32, name_len u8, name; `>=7500`: end_offset u64,
     num_properties u64, property_list_len u64, name_len u8, name; затем
     свойства (num_properties штук, ровно property_list_len байт), затем
     вложенные узлы до end_offset; null-record (все нули 13/25 байт) — конец
     списка узлов. Проверять: границы/overflow, end_offset в пределах
     родителя/файла, монотонность, property_list_len, глубину (лимит напр.
     64), количество узлов/свойств (лимиты), размер файла (напр. 256 MiB),
     имена UTF-8/ASCII (непустые, разумная длина).
   - Свойства: типы `Y` i16, `C` bool u8, `I` i32, `F` f32, `D` f64,
     `L` i64, `S` string (u32 len + bytes; строки для имён), `R` raw
     (u32 len + bytes), массивы `f/d/l/i/b` (u32 array_len, u32 encoding,
     u32 compressed_len, data; encoding 0 — raw, 1 — zlib; проверить длины/
     лимиты, распаковать через собственный zlib/inflate с max_output =
     array_len*elem_size; ошибки -> типизированная ошибка, без паники/OOM);
     неизвестный тип -> `UnsupportedProperty`.
   - `FbxProperty`/`FbxNode` (приватные или pub(crate)): представление
     значений; доступ к дочерним узлам по имени; лимиты.
2. **Извлечение геометрии**:
   - Найти в `Objects` узлы `Geometry` (subtype `"Mesh"`): `Vertices`
     (double array, длина кратна 3), `PolygonVertexIndex` (int array;
     отрицательное значение `v` = последний индекс полигона, реальный
     индекс `-v - 1`; fan-триангуляция полигонов с >=3 вершинами; вырожденные
     полигоны/индексы вне диапазона/незакрытый полигон -> ошибка
     `InvalidGeometry` без паники).
   - `LayerElementNormal` (если есть): `Normal` (double array, длина кратна
     3), `MappingInformationType` (`ByPolygonVertex`/`ByVertice`/
     `ByControlPoint`) и `ReferenceInformationType` (`Direct`/`IndexToDirect`
     при наличии `NormalsIndex`/`Index` — поддержать; если несовместимо/
     массив не той длины -> ошибка `InvalidGeometry`); на выходе — нормали
     на выходную вершину (при отсутствии слоя — без нормалей).
   - `LayerElementUV` (если есть): `UV` (double array, длина кратна 2),
     `UVIndex` (int array, если `IndexToDirect`), `MappingInformationType`
     (`ByPolygonVertex`/`ByControlPoint`/`ByVertice`) и
     `ReferenceInformationType` (`Direct`/`IndexToDirect`); отсутствие UV ->
     `[0,0]`; несовместимости -> ошибка.
   - Каждая выходная вершина (позиция/UV/нормаль) соответствует углу
     полигона (как в OBJ-парсере); треугольники — fan из первого угла;
     проверить лимиты `MAX_MESH_VERTICES`/`MAX_MESH_INDICES` через
     `MeshAsset::new(...).with_normals(...)`; затем `MeshAsset::converted(
     options)` (T-061: оси/единицы/UV flip/winding через GA).
   - `Model`-трансформы (если просто): узлы `Objects/Model` с `Lcl
     Translation` (3 double), `Lcl Rotation` (3 double, градусы XYZ), `Lcl
     Scaling` (3 double) и `Connections` (`C`-узлы: `"OO"`, child id, parent
     id): связать `Geometry` id (свойство id узла Geometry, обычно i64) с
     `Model` id; вернуть `FbxMesh { name: String, mesh: MeshAsset,
     translation: [f32;3], rotation_degrees: [f32;3], scale: [f32;3] }`;
     если связи/свойств нет — дефолты [0,0,0]/[1,1,1]; валидировать finite;
     **не** запекать transform в вершины (метаданные для рендера/GA).
   - Имя меша: из имени объекта (`Geometry` node property string, обычно
     `Name\x00\x01Geometry` — очистить суффикс/класс до `Name`, пустое ->
     `"mesh"`; или `"mesh_<index>"`), ограничить длину/санитизировать
     (контрольные символы убрать/ошибка); одинаковые имена допустимы.
   - Публичное API: `pub fn parse_fbx_meshes(data: &[u8], options:
     MeshImportOptions) -> Result<Vec<FbxMesh>, FbxError>` (или
     `import_fbx_meshes`; лимит числа мешей напр. 64/256, иначе
     `TooManyMeshes`), `FbxMesh` pub поля/геттеры, `FbxError` (`Debug/Clone?
     Eq? Display + Error`, `From<AssetError>`/`From<ImageError>` при
     необходимости): `InvalidMagic`, `UnsupportedVersion(u32)`, `Truncated`,
     `InvalidFormat`/`InvalidNode`, `UnsupportedProperty(u8)`,
     `UnsupportedEncoding(u32)`, `Decompression`, `LimitExceeded`,
     `InvalidGeometry`, `MissingGeometry`, `TooManyMeshes`,
     `NonFinite`, `AllocationFailed`, `Asset(AssetError)` — без паник.
3. **Тесты** (`#[cfg(test)]`, свой синтетический **бинарный FBX builder** в
   тестах; без внешних файлов):
   - builder: пишет заголовок/версию 7400 (u32 offsets) и 7500 (u64),
     узлы с null-record, свойства Y/C/I/F/D/L/S/R, массивы f/d/i/l/b raw и
     zlib (сделать простой zlib stored-block или использовать
     deflate/fixed? — допустим stored zlib блоки с adler32/crc;
     проверить, что наш inflate его читает; либо сжатие реальным
     deflate-кодировщиком, если есть; главное протестировать encoding=1);
   - треугольник/квад/полигон (fan) -> MeshAsset (вершины/UV/нормали/
     индексы/треугольники), нормали ByPolygonVertex/ByControlPoint/
     IndexToDirect, UV Direct/IndexToDirect/ByControlPoint, без нормалей/UV;
     несколько Geometry -> несколько FbxMesh; имена (с суффиксом
     `\x00\x01Geometry` и без);
   - Model transform: Lcl Translation/Rotation/Scaling + Connections -> поля
     FbxMesh; без Connections -> дефолты; несколько моделей;
   - применение `MeshImportOptions` (T-061): Z-up/LH/scale/UV flip меняют
     результат конвертации (проверить одну точку/нормаль/winding/UV);
   - ошибки: неверный magic/версия (7100? 8000), усечённые заголовок/узел/
     свойства/массив, end_offset за границей/назад, name_len=0/огромный,
     глубина/лимиты, неизвестный тип свойства/encoding, битый zlib,
     array_len неверный/overflow, Polygons с индексом вне диапазона/
     незакрытым, неверные длины Normal/UV/mapping, слишком много мешей;
     случайные/мутированные входы (детерминированный набор) -> Result без
     паник; `FbxError: Display + Error + source`; детерминизм; отсутствие
     `unwrap/expect/panic!/#[allow]/unsafe/TODO` в библиотечной части;
     существующие тесты зелёные; `cargo test --lib` (646+), `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` (0).
4. **Оформление**: doc-комментарии на английском; поддерживаемый subset/
   версии/формат узлов/свойств/маппингов/лимиты — в module docs. Файлы:
   `fbx.rs`, `lib.rs`, при необходимости минимально `image.rs` (только
   открыть pub(crate) inflate-обёртку). MSRV 1.70. Локально: rustfmt,
   тесты, check, clippy; полные гейты не запускай. Отчёт по Agents.md с
   временем, поддержанным subset/лимитами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне разрешённого
  объёма.
- Парсер без проверки границ/overflow/лимитов (паника/OOM на битом файле),
  нет поддержки 64-битных заголовков 7500 или zlib-массивов (encoding=1),
  нет нормалей/UV/полигонов/Model-метаданных, конвертация осей в обход
  T-061/GA, тесты только на happy path/без синтетических бинарных фикстур.
- Игнорирование несовместимых mapping/длин, паника на отрицательных
  индексах/незакрытом полигоне/случайных байтах.

## Не-цели
- ASCII FBX, скелеты/анимации/скиннинг, материалы/текстуры/embedded media,
  запекание Model transform в вершины, выбор модели/фильтры, FBX 6.x,
  реальные внешние FBX-файлы в тестах (синтетика достаточна), интеграция в
  демо (T-062b/DEMO-003).
