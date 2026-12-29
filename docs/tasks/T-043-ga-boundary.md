# T-043 — Границы `math.rs ↔ GA` и семантика направлений/плоскостей

Статус: done (принято 29.12.2026; полные гейты — в конце смены). P0.
ADR-011 п.6. Зависит от T-040 (done).
Получено: 2026-12-29 23:57 GMT+3. Возвращено: 2026-12-29 23:59 GMT+3.
Длительность (факт): 2 мин.

## Результат приёмки
- `ga.rs`: `Pga3d::point_from_array`/`point_to_array`, boundary-конверсии
  Vector3 для точки/направления/плоскости (`point_*_vector3`,
  `direction_*_vector3`, `plane_*_vector3`), `Motor::transform_direction`
  через идеальную точку w=0; doc-раздел «Points, directions, and planes»;
  тесты эквивалентности Motor↔Quaternion/Matrix4, column-major, round-trip,
  инвариантности направления к переносу, ошибок.
- `math.rs`: модуль/типы помечены как boundary/compatibility (ADR-011,
  T-043), новые внутренние API — только GA; публичные сигнатуры сохранены;
  добавлены doc-комментарии и тесты boundary-семантики.
- Локально: `cargo test --lib` — 196 passed; `cargo check` ok.

## Цель
Зафиксировать `math.rs` как boundary/compatibility-слой и дать явные,
документированные, протестированные конверсии между GA (центральный аппарат)
и `Vector3`/`Quaternion`/`Matrix4` (GPU/форматы/platform), не допуская
расползания новых quaternion/vector-центричных внутренних API.

## Текущее состояние
- `ga.rs`: `Pga3d` (grade-3 точки, grade-1 плоскости/векторы), `Motor`
  (`from/to_quaternion`, `from/to_matrix`, `apply_point`), `GaError`.
- `math.rs`: `Vector3`, `Quaternion`, `Matrix4` (используются в render Camera,
  native/SceneApp, game Transform2D, тестах, тестах ga).

## Объём
1. **Конверсии/семантика в `ga.rs` (или небольшом `ga/convert` внутри ga.rs)**:
   - `point`/`extract_point` уже есть; добавить ясные helper-функции
     `point_from_array`/`point_to_array` (или эквивалент) и
     **направления**: `Motor::transform_direction([f32;3])` через идеальную
     точку (point_homogeneous с w=0) с проверкой, что перенос не влияет, а
     поворот вращает; документировать разницу «точка vs направление vs
     плоскость» (grade-1 `vector` — это плоскость/нормаль с d; при переносе
     получает e0-offset).
   - Проверить/добавить `Pga3d::from_vector3`/`to_vector3` или явные имена
     (не путать направление и плоскость); никаких неоднозначных «vector»
     конверсий без документации.
2. **Boundary-конверсии** (в `ga.rs` и/или `math.rs`, без ломания публичного
   API `math.rs`):
   - `Motor ↔ Quaternion` (уже есть — проверить/допокрыть тестами
     эквивалентности вращения вектора с `Quaternion::rotate_vector` или
     аналогом из `math.rs`);
   - `Motor ↔ Matrix4` (уже есть — тесты `Matrix4` transform point vs
     `Motor::apply_point`, transpose/column-major, invalid matrices rejected);
   - `Vector3` ↔ GA направления/плоскости/точки — только с явными именами и
     документацией; если конверсия в `math.rs` — пометить doc-comment
     «boundary/compatibility, ADR-011».
3. **Правило для будущих API**: в `math.rs`/документации зафиксировать, что
   новые внутренние подсистемы не добавляют новых vector/quaternion-центричных
   типов/API; `math.rs` — только boundary/legacy. Обновить doc-comment в
   `math.rs` (модуль) со ссылкой на ADR-011/T-043.
4. **Тесты** (детерминированные, с допусками):
   - для набора моторов (identity, поворот, перенос, композиция, axis-angle,
     from_matrix) проверить:
     - `Motor::to_matrix` → `Matrix4` transform point == `Motor::apply_point`;
     - `Motor::to_matrix` → `from_matrix` round-trip по точкам;
     - `Motor::to_quaternion`/`from_quaternion` round-trip и вращение вектора
       через кватернион == `transform_direction`;
     - `transform_direction` не зависит от переноса, зависит от поворота;
     - направление vs плоскость vs точка: явные тесты различий (перенос
       сдвигает плоскость, не меняет направление/идеальную точку; точка
       сдвигается).
   - ошибки: NaN/Inf/вырожденные кватернионы/матрицы -> `GaError`/`MathError`.
5. **Файлы**: `ga.rs`, `math.rs` (только doc/compat-хелперы и тесты, без
   ломания существующих API), при необходимости `lib.rs` не менять. Не трогай
   docs/CHANGELOG/README/main.rs/audio*/render. Без зависимостей/unsafe,
   MSRV 1.70, локальные проверки: rustfmt, `cargo test --lib ga::`/
   `cargo test --lib math::`/`cargo test --lib`, `cargo check`. Отчёт с
   временем.

## Критерии приёмки
- Конверсии однозначны и задокументированы; тесты доказывают эквивалентность;
  `math.rs` помечен как boundary; нет регрессий существующих тестов.
