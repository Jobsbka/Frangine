# T-044c — Геометрические преобразования мешей через GA-моторы

Статус: done (принято 30.12.2026; полные гейты — в конце смены). P0/P1
(центральный матаппарат, ADR-011 п.5, T-044). Зависит от T-040/T-043/T-032.
Получено: 2026-12-30 00:09 GMT+3. Возвращено: 2026-12-30 00:10 GMT+3.
Длительность (факт): 1 мин.

## Результат приёмки
- `assets.rs`: `MeshAsset::transformed(&Motor)` (позиции через
  `apply_point`, UV/индексы без изменений, нормали через `transform_direction`
  с нормализацией и отказом нулевых/неконечных), `transformed_in_place`
  (транзакционно), `translate`/`rotate` обёртки через `Motor::translation/
  rotation` + transformed; `AssetError::Ga(GaError)` с Display/From.
- Тесты: identity/поворот 90° Z/X/перенос/композиция, UV/индексы сохранены,
  исходник не мутирован, нормали/перенос, ошибки нулевой/NaN нормали/позиции/
  overflow/битого индекса, атомарность in-place, Display/From; локально
  `cargo test --lib assets::` — 25 passed; всего 219 lib-тестов.

## Цель
Дать CPU-геометрии мешей GA-путь: преобразование вершин-точек мотором и
нормалей-направлений (без переноса), с валидацией/типизированными ошибками и
тестами. Это шаг миграции мешей/сцены на GA (ADR-011); GPU-граница (Mat4/
шейдеры) не меняется.

## Текущее состояние
- `assets.rs`: `MeshAsset { vertices: Vec<Vertex3 { position, uv }>,
  normals: Option<Vec<[f32;3]>>, indices }`; `with_normals`, `normals`,
  `has_normals`, `AssetError` (Io/InvalidFormat/UnsupportedFormat/
  InvalidDimensions/InvalidMesh/SizeLimit/PoisonedLock/Image/
  InvalidSearchPath).
- `ga.rs`: `Motor::apply_point([f32;3])` (grade-3 point, перевод), `Motor::
  transform_direction([f32;3])` (идеальная точка w=0, перенос игнорируется),
  `GaError`; T-043 тесты эквивалентности.
- `render.rs::Renderable` уже хранит `Motor`, но геометрия мешей как данные
  ещё не имеет GA-трансформаций.

## Объём
1. В `assets.rs` (или `ga.rs` + assets, но не ломая публичный API):
   - `MeshAsset::transformed(&self, motor: &Motor) -> Result<MeshAsset,
     AssetError>` (новый вариант `AssetError::Ga(GaError)` + Display/From,
     обнови матчи если нужно): копия меша с `position' = motor.apply_point(p)`,
     uv без изменений, `normals' = motor.transform_direction(n)` (если есть;
     нормализуй/проверь конечность/ненулевость? если направление нулевое —
     верни ошибку `InvalidMesh`/`GaError` или сохрани — задокументируй;
     предпочтительно нормализовать и отклонять нулевые/неконечные);
     индексы без изменений; лимиты/overflow/NaN -> типизированная ошибка;
     результат проходит `MeshAsset::new`/валидацию.
   - `MeshAsset::transformed_in_place`/мутация по желанию (если чисто),
     `MeshAsset::translate/rotate` helpers через моторы (могут быть тонкими
     обёртками над `Motor::translation/rotation` + transformed) — если
     добавляешь, покрой тестами и задокументируй.
   - `MeshAsset::compute_normals()`? Опционально, если просто: плоские/
     усреднённые нормали из треугольников (signed area cross) — но не
     обязательно; не делай заглушку. Фокус — transformed.
2. Тесты (`assets.rs`):
   - тетраэдр/треугольник без нормалей: identity motor -> равенство; поворот
     90° вокруг Z -> ожидаемые координаты; перенос -> сдвиг; композиция
     rotation+translation; uv/индексы сохраняются; исходный меш не мутирован;
   - меш с нормалями (например, плоскость нормаль [0,0,1]): поворот 90°
     вокруг X -> [0,-1,0] (проверь по конвенции `transform_direction`),
     перенос не меняет нормаль; нулевая/NaN нормаль -> ошибка;
   - ошибки: NaN/overflow позы/вершин/normal; лимиты; AssetError::Ga Display;
   - существующие тесты assets/парсеров/рендера зелёные; `cargo test --lib`.
3. Файлы: `assets.rs` (при необходимости минимальные helper'ы в `ga.rs`,
   если не хватает, но лучше использовать существующие `apply_point`/
   `transform_direction`; не менять `render.rs`/GL). Не трогать
   docs/CHANGELOG/README/main.rs/platform*. Без зависимостей/unsafe, MSRV 1.70.
   Локально: rustfmt, `cargo test --lib assets::`, `cargo test --lib`,
   `cargo check`; полные гейты не запускать. Отчёт по Agents.md с временем.

## Не-цели
- Менять бинарный формат Mesh v3 (T-032) без необходимости; GPU-скиннинг/
  анимация; редактор.
