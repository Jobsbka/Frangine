# T-061 — Конвертация осей/единиц/рук/UV для импорта мешей (OBJ/FBX-фундамент, GA)

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 13:30 GMT+3 (в задании ~13:32). Возвращено: 2026-12-30
13:33 GMT+3. Длительность (факт): 3 мин.

## Результат приёмки
- Канонические соглашения 3Tone (module docs `mesh_import.rs`): RH, +Y up,
  +X right, -Z forward, метры; UV top-left (v вниз); front-face CCW.
- `CoordinateSystem {RightHandedYUp, RightHandedZUp, LeftHandedYUp,
  LeftHandedZUp}` (`is_left_handed`, `up_axis`, `as_str`, строгий parse);
  `MeshImportOptions {source, unit_scale, flip_v}` (`identity`/Default:
  RH YUp/1.0/false; `obj_default`: flip_v=true; validate unit_scale finite
  1e-6..=1e6).
- Формулы source->engine: RH YUp identity; RH ZUp `Motor::rotation(X,-90°)`
  -> (x,z,-y) det+1; LH YUp отражение через GA-плоскость z=0 (plane(0,0,1,0)
  сэндвич) -> (x,y,-z) det-1; LH ZUp сначала rotation(X,-90°), затем
  отражение канонической z=0 -> (x,z,y) det-1; winding reverse при det<0;
  позиции PGA3D point + GA rotation/reflection + unit_scale (f64->f32
  checked); нормали ideal-point/GA направление без масштаба + нормализация
  (zero/near-zero -> Ga(DegenerateNorm), NaN/Inf -> InvalidMesh); UV
  flip_v ? [u,1-v] : [u,v]; лимиты/try_reserve; исходник не мутируется;
  пустой меш/без нормалей поддержаны.
- `assets.rs`: `MeshAsset::converted(options)`, `from_obj_with_options(text,
  options)`, `from_obj` делегирует identity-конверсию; `AssetError::
  MeshImport(MeshImportError)` (+Display/Error::source/From),
  `MeshImportError::{InvalidUnitScale, UnknownCoordinateSystem}`.
- 16 тестов `mesh_import::` (все 4 системы точки/направления/нормали/оси,
  нормализация, winding/CCW/геометрическая нормаль, scale 0.01/2.54 без
  масштабирования нормалей, flip_v, obj_default, ошибки scale/нормалей/NaN/
  overflow/индексов, пустой/без нормалей, детерминизм/неизменность, from_obj
  vs from_obj_with_options для всех систем, ошибки парсинга OBJ); `cargo
  test --lib` — 646 passed; `cargo clippy --lib --tests -- -D warnings` — 0
  ошибок.
- Замечания/риски: `from_obj` теперь нормализует vn и отклоняет нулевые vn
  (DegenerateNorm) — для валидных unit-нормалей поведение совместимо;
  неполный хвост индексов (не кратный 3) копируется без разворота (mesh
  всё равно отклоняется валидацией); реальные ассеты `3tone/examples/3d/
  cat_obj` (OBJ 40MB, 382k verts/490k faces, MTL с PBR-картами 8192²) —
  проверить импорт/производительность отдельно (T-061b/T-062).
Основание: обратная связь владельца по DEMO-002 (30.12.2026: «сложная
геометрия… fbx/obj… правильно конвертить с учётом мат. движка нашего»),
`docs/DEMOS.md` DEMO-003; текущий `assets.rs` (`MeshAsset::from_obj` —
парсер OBJ v/vt/vn, fan, отрицательные индексы), `ga.rs` (`Pga3d` точки/
плоскости/векторы/сэндвич, `Motor`). Зависит от T-005/T-032/T-043/T-044c.

## Цель
Ввести **канонические соглашения движка** и переиспользуемый слой конвертации
импортированной геометрии: `CoordinateSystem` (RH/LH, Y-up/Z-up),
`unit_scale` (единицы источника → метры движка), `flip_v` (UV origin),
конвертация **через GA** (`Pga3d` точки/направления, отражение плоскостным
сэндвичем, моторы/масштаб) с корректным изменением обхода треугольников при
смене рукости и нормалей; API `MeshAsset::converted(&options)` и
`MeshAsset::from_obj_with_options(text, options)` для OBJ; существующий
`from_obj` сохраняет прежнее поведение. Это фундамент для FBX-импортёра
(T-062) и для DEMO-003.

## Соглашения движка (задокументировать в module/asset docs)
- **Каноническая система 3Tone**: правая (right-handed), **+Y вверх**,
  +X вправо, **-Z вперёд** (как `Camera`/OpenGL), +Z — к зрителю; единицы —
  **метры** (масштаб задаётся `unit_scale`).
- **UV**: канонический origin — **верх-лево** (v вниз; как UI/текстуры
  движка, `glTexImage2D` top-down); `flip_v` инвертирует `v -> 1 - v`
  (типично для OBJ, где vt origin bottom-left).
- **Front-face**: внешняя CCW-ориентация (как в существующих демо/шейдерах);
  при отражении (LH→RH) обход каждого треугольника **разворачивается**
  (swap индексов 1/2), нормали отражаются тем же преобразованием и
  нормализуются.

## Объём
Файлы: новый `3tone/rust/src/mesh_import.rs` + строка `pub mod mesh_import;`
в `lib.rs`; минимальные правки `3tone/rust/src/assets.rs` (методы
`MeshAsset::converted`, `from_obj_with_options`, при необходимости экспорт
хелпера парсера; не ломать существующий API/тесты). Другие файлы не трогать.
1. **`mesh_import.rs`**:
   - `CoordinateSystem` (enum Copy/Eq): `RightHandedYUp`, `RightHandedZUp`,
     `LeftHandedYUp`, `LeftHandedZUp`; методы `is_left_handed()`,
     `up_axis()`/`as_str()`/`parse()` (если просто; строгий lowercase).
   - `MeshImportOptions { pub source: CoordinateSystem, pub unit_scale: f32,
     pub flip_v: bool }` (Copy/Debug/PartialEq); `Default`/`identity()` —
     `RightHandedYUp`, `unit_scale=1.0`, `flip_v=false` (полная совместимость
     с `from_obj`); `obj_default()` — `RightHandedYUp`, `1.0`, `flip_v=true`
     (типичный OBJ bottom-left; удобно для T-062/DEMO-003); `validate()`
     (unit_scale finite в `1e-6..=1e6`; иначе `AssetError::InvalidImportOptions`
     или новый `MeshImportError` — лучше типизировать в `AssetError`/новом
     `MeshImportError` + `From`; без паник).
   - Матрица/GA-преобразование `source -> engine`:
     * RH Y-up: identity;
     * RH Z-up: `(x, y, z) -> (x, z, -y)` (поворот вокруг X на -90°,
       right-handed; проверить, что +Z-up и +Y-forward переходят в +Y-up и
       -Z-forward);
     * LH Y-up: reflection Z (`(x,y,z)->(x,y,-z)`, determinant -1, через
       GA-плоскость z=0 сэндвичем `P * X * P`, P = plane(0,0,1,0)));
     * LH Z-up: reflection Z + Z-up→Y-up (порядок задокументируй;
       determinant -1; winding reverse один раз).
     Позиции — через `Pga3d` точки (канонические) + GA отражение/поворот
     (моторы `Motor::rotation`/`Pga3d` сэндвич) + умножение на `unit_scale`
     (dilation — скалярный GA-оператор; checked f64->f32, overflow ->
     ошибка); нормали — через `transform_direction`/GA-плоскостной сэндвич
     (без масштаба, нормализовать; нулевая/неfinite -> ошибка); UV —
     `flip_v ? [u, 1-v] : [u, v]` (проверить finite); индексы — при
     determinant<0 разворачивать каждую тройку `[i0,i1,i2] -> [i0,i2,i1]`;
     результат `MeshAsset::new(...).with_normals(...)` если нормали были;
     исходный меш не мутируется; проверки лимитов/overflow/finite.
   - Функция `convert_mesh(mesh: &MeshAsset, options: MeshImportOptions) ->
     Result<MeshAsset, AssetError>` (или `MeshAsset::converted`) —
     переиспользуемая для любых мешей (FBX и т.п.).
   - Тесты: для каждого `CoordinateSystem`: известные точки/направления
     (например, (1,2,3)) → ожидаемые координаты движка (по формулам выше);
     нормали (например, (0,0,1) в RH Z-up -> (0,1,0)? проверить по формуле:
     (x,y,z)->(x,z,-y): (0,0,1)->(0,1,0) да; LH Y-up (0,0,1)->(0,0,-1) и
     winding reversed); проверка handedness/up_axis; determinant/CCW
     сохранение (геометрическая нормаль треугольника после конвертации
     соответствует преобразованной нормали); `unit_scale=0.01/2.54`
     (позиции умножаются, нормали нет); `flip_v`; `validate()` ошибки
     (0/negative/NaN/Inf/слишком большой/маленький); нулевая нормаль ->
     ошибка; отсутствие нормалей -> без нормалей; пустой меш (0 вершин/индексов)
     — по политике существующего MeshAsset (пустой меш допустим? проверить
     существующий `MeshAsset::new`; не ломать); детерминизм; `from_obj`
     (старый) не изменился; `from_obj_with_options` на простом OBJ (v/vt/vn,
     face) с `obj_default()`/`identity()`/Z-up/LH-вариантами; UV/indices
     корректны; ошибки парсинга OBJ сохраняются.
2. **`assets.rs`**:
   - `MeshAsset::converted(&self, options: MeshImportOptions) ->
     Result<MeshAsset, AssetError>` (делегирует `mesh_import::convert_mesh`);
   - `MeshAsset::from_obj_with_options(text: &str, options:
     MeshImportOptions) -> Result<MeshAsset, AssetError>`: существующий
     `from_obj_limited` парсит, затем `converted(options)`; `from_obj`
     вызывает `from_obj_with_options(text, MeshImportOptions::identity())`
     (тесты/API совместимы); при необходимости `AssetError` вариант для
     опций импорта (Display/From; без ломки существующих тестов) — или
     использовать `AssetError::InvalidMesh`/`SizeLimit` с документированной
     политикой; предпочтительно новый типизированный вариант
     `InvalidImportOptions`/`MeshImport` (обнови match в `mesh_import`).
   - Опционально `AssetManager::load_mesh_obj_with_options` (если просто:
     путь + options, кэш не путать с обычным; иначе не добавлять — T-062
     может работать с MeshAsset::from_obj_with_options напрямую; не
     усложняй).
3. **Оформление/проверки**: doc-комментарии на английском; канонические
   соглашения/формулы/порядок преобразований/влияние на winding — в module
   docs. MSRV 1.70, zero-deps, без `unsafe`/`#[allow]`/`unwrap()`/`panic!` в
   библиотечном коде. Локально: rustfmt изменённых файлов, `cargo test --lib
   mesh_import::`, `cargo test --lib assets::`, `cargo test --lib`, `cargo
   check`, `cargo clippy --lib --tests -- -D warnings` (0 ошибок). Полные
   гейты не запускай. Отчёт по Agents.md с временем, формулами/соглашениями и
   рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне
  `mesh_import.rs`/`assets.rs`/`lib.rs`.
- Конвертация «на глаз» без GA/формул/проверки handedness (забыли reverse
  winding/нормали), масштаб применяется к нормалям или не применяется к
  позициям, UV flip неверный/неfinite, NaN/overflow/нулевая нормаль проходят
  молча, ломается `from_obj`/существующие тесты.
- Тесты только на happy path; нет проверок всех систем координат/winding/
  единиц/ошибок/совместимости.

## Не-цели
- FBX-парсер (T-062 — использует `convert_mesh`/`MeshImportOptions`),
  выбор объектов/групп OBJ (если не успевается — отдельная задача), тангенты,
  анимации/скелеты, материалы из OBJ/FBX, изменение `3MSH` формата.
