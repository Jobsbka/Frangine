# T-047a — GA-объектная алгебра: GaValue, GaField (сетка), GaOperator, JSON

Статус: done (принято 30.12.2026 после построчного ревью; полные гейты — в
конце смены). Получено: 2026-12-30 00:34 GMT+3. Возвращено: 2026-12-30 00:37
GMT+3. Длительность (факт): 3 мин.

## Результат приёмки
- `ga_field.rs`: `DomainRole` (Geometry/Space/Light/Sound/Animation/Ui/Generic,
  строгий parse/as_str), `GaValue` (приватные Pga3d+role, finite-валидация,
  JSON schema 1 `{schema,role,coeffs[16]}` со строгим разбором/отказами),
  `GaField` (3D-сетка, dims 1..=64, лимит 65 536 сэмплов, checked total,
  finite origin/spacing>0, `index = x + y*nx + z*nx*ny`, `new/from_fn/get/set/
  contains/sample_nearest/sample_trilinear` с edge clamp и трилинейной
  интерполяцией через GA scale/add без аллокаций, точный узел возвращается
  без интерполяции), `GaOperator` (object-safe) + `MotorOperator` (валидация/
  нормализация мотора, роль-проверка, сэндвич через `apply_multivector`) +
  `apply_operator`, `GaFieldError` (`Display + Error + source`, +`InvalidMotor`
  для `GaError`).
- Соглашения задокументированы: порядок индекса z-outer/y/x, clamp вне поля,
  `round` half away from zero для nearest, JSON strict/неизвестные ключи
  отклоняются, `GaField` JSON отложен на T-051/позже.
- 28 тестов `ga_field::` (роли, валидация, границы/лимиты, индекс/доступ,
  nearest/trilinear аналитика/clamp/overflow, set атомарность, JSON
  round-trip/отказы, мотор-оператор/роли/полиморфизм, Display/source);
  `cargo test --lib` — 314 passed; `cargo clippy --lib --tests -- -D warnings`
  — 0 ошибок.
- Замечание ревью: веса трилинейной интерполяции считаются в f64 и
  приводятся к f32 по углам (возможна разница в 1 ulp от идеальной суммы 1,
  тесты используют допуск) — приемлемо для CPU-эталона; `Pga3d::scale/add`
  checked-проверки ловят overflow.
Основание: `docs/GA_OBJECT_ALGEBRA.md`, `docs/ADR/ADR-013-ga-object-algebra.md`
(T-047 — контракт/спецификация; этот инкремент — базовые типы без доменной
физики). Зависит от T-040/T-043/T-048/T-049 (done).

## Цель
Материализовать формальную модель ADR-013 в переиспользуемом модуле:
`GaValue` (мультивектор + доменная роль), `GaField` (детерминированная
3D-сетка мультивекторов с трилинейной выборкой без аллокаций), `GaOperator`
(правило преобразования роли/значения, object-safe) с базовым `MotorOperator`,
строгая JSON-сериализация `GaValue` (схема 1) через собственный `json.rs`,
лимиты и типизированные ошибки. Никакой «магической физики» — это фундамент
для T-051/T-052 и будущих волновых/полевых операторов.

## Объём (новый модуль `3tone/rust/src/ga_field.rs` + одна строка
`pub mod ga_field;` в `lib.rs`; другие файлы не трогать)
1. **Типы**:
   - `DomainRole` (enum, `Copy + Eq + Hash`): `Geometry`, `Space`, `Light`,
     `Sound`, `Animation`, `Ui`, `Generic` (можно добавить/уточнить, но
     задокументировать); `as_str()` и `parse(&str) -> Result<Self, GaFieldError>`
     (строгие имена, регистрозависимые, ошибка на неизвестную роль).
   - `GaValue { value: Pga3d, role: DomainRole }` (поля приватные или pub с
     инвариантом finite — лучше приватные + конструктор): `new(value, role)
     -> Result<Self, GaFieldError>` (проверка `value.validate()`/finite),
     `motor`/`raw`/`value()`, `role()`, `with_role(role)`, `approx_eq` при
     необходимости. `Clone/Copy/Debug/PartialEq`.
   - `GaField { dims: [u32; 3], origin: [f32; 3], spacing: [f32; 3],
     role: DomainRole, samples: Vec<Pga3d> }`:
     * `LIMITS`: `MAX_FIELD_SAMPLES = 65_536`, `MAX_FIELD_DIM = 64` (каждая ось
       1..=64), `dims` ненулевые; total = x*y*z checked (overflow ->
       `TooManySamples`), равен `samples.len()`; `origin`/`spacing` finite,
       `spacing > 0`; все `Pga3d` samples finite.
     * `new(dims, origin, spacing, role, samples) -> Result<Self, GaFieldError>`
       (валидация, без паник; `try_reserve`/лимиты);
     * `from_fn(dims, origin, spacing, role, f: impl Fn([u32;3]) -> Result<Pga3d,
       GaFieldError>) -> Result<Self, GaFieldError>` — детерминированная сборка
       в порядке z-major/y/x (задокументируй точный порядок индекса:
       `index = x + y*nx + z*nx*ny`), лимиты/ошибки;
     * геттеры `dims()`, `origin()`, `spacing()`, `role()`, `samples()`,
       `len()`, `index(x,y,z) -> Result<usize, GaFieldError>` (bounds ->
       `IndexOutOfBounds`), `get(x,y,z) -> Result<Pga3d, GaFieldError>`;
     * `sample_trilinear(position: [f32; 3]) -> Result<Pga3d, GaFieldError>`:
       finite-проверка позиции; координаты сетки `g = (position - origin) /
       spacing`; **edge clamp** каждой оси в `0..=dims-1` (задокументировать
       политику: вне поля — крайние значения); трилинейная интерполяция
       компонентов через GA-операции (`Pga3d::scale`/`add`) с checked
       проверками finite/overflow; без аллокаций (фиксированный массив 8
       соседей / fold). Для `dims=1` по оси интерполяция вырождается в
       постоянную; для точного узла возвращается узел.
     * `sample_nearest(position) -> Result<Pga3d, GaFieldError>` (round с
       clamp, задокументировать half-up или `round`); возможно
       `contains(position) -> bool` (finite).
     * `set(x,y,z,value) -> Result<(), GaFieldError>` (валидация finite/bounds)
       или `map_samples` — по желанию, но без ломания инвариантов.
   - `GaOperator` trait (object-safe): `fn input_role(&self) -> DomainRole;`
     `fn output_role(&self) -> DomainRole;`
     `fn apply(&self, value: &GaValue) -> Result<GaValue, GaFieldError>;`
     `MotorOperator { motor: Motor, input_role: DomainRole, output_role:
     DomainRole }` (конструктор с валидацией unit/finite мотора; `apply`:
     несовпадение роли -> `OperatorRoleMismatch`; `motor.apply_multivector(
     &value.value)` -> `GaValue` с `output_role`; ошибки GA маппятся).
     Можно добавить `apply_operator(op: &dyn GaOperator, value: &GaValue)`
     для демонстрации полиморфизма.
   - `GaFieldError`: `Display + Error` (+ `From<GaError>`/`source`), варианты
     для NonFinite/InvalidRole/InvalidDims/TooManySamples/InvalidSpacing/
     SampleCountMismatch/IndexOutOfBounds/OperatorRoleMismatch/
     NumericOverflow/AllocationFailed/InvalidJson/UnsupportedSchema.
2. **JSON `GaValue`** (через `crate::json`, без serde; схема 1):
   - `to_json_value(&self) -> Result<json::Value, GaFieldError>`:
     объект `{ "schema": 1, "role": "<role>", "coeffs": [16 чисел] }`
     (порядок коэффициентов — как у `Pga3d::coefficients()`; задокументируй).
   - `from_json_value(value: &json::Value) -> Result<Self, GaFieldError>`:
     строгая проверка: только объект, обязательные поля, `schema` ровно 1
     (`UnsupportedSchema`), нет лишних ключей? (реши и задокументируй;
     предпочтительно отклонять неизвестные ключи), `role` строка -> parse,
     `coeffs` ровно 16 конечных чисел -> `Pga3d::from_coefficients` (или
     эквивалент) + `GaValue::new`; любые ошибки -> типизированная
     `InvalidJson`/`UnsupportedSchema`/`InvalidRole` без паник.
   - Round-trip `to_json_value -> json::to_string -> json::parse_json ->
     from_json_value`; отказы: неверная схема, лишний/недостающий ключ,
     15/17 коэффициентов, NaN/Inf (если парсер их не пропустит — проверь),
     неизвестная роль, не-объект.
3. **GA/производительность**: выборка/операторы — фиксированные массивы,
   без аллокаций в `sample_*`/`apply`; `Pga3d` — единственный контейнер
   значения; не вводить параллельные vector-формулы. `GaField` не обязан
   сериализоваться в JSON в этом инкременте (T-051/позже), но doc-комментарий
   об этом.
4. **Тесты** (`#[cfg(test)]`, строгие):
   - `DomainRole` parse/as_str/неизвестная роль;
   - `GaValue` new valid/invalid (NaN/Inf), role switch;
   - `GaField`: new/from_fn (порядок индекса, точные узлы), invalid dims
     (0, >64), total overflow/TooManySamples, sample count mismatch,
     nonfinite origin/spacing, spacing<=0, nonfinite sample; `index`/`get`
     bounds; `sample_nearest` (центры/границы/clamp/вне поля); `sample_trilinear`
     (точный узел, середина между узлами — аналитическое среднее, углы,
     clamp вне поля, dims=1, NaN позиция -> ошибка, overflow/большие
     координаты -> ошибка/конечный результат по политике); `set` (если
     добавлен) валидация/атомарность; детерминизм; отсутствие `unwrap()` в
     библиотечном коде;
   - `MotorOperator`: перенос/поворот значения-точки/плоскости через мотор,
     смена роли, несовпадение роли -> ошибка, невалидный мотор -> ошибка,
     полиморфизм `&dyn GaOperator`;
   - JSON round-trip/rejections; `GaFieldError: Display + Error + source`;
   - existing `cargo test --lib` зелёные; `cargo clippy --lib --tests -- -D
     warnings` — 0 ошибок.
5. **Оформление**: doc-комментарии на английском, контракт/единицы/порядок
   индекса/политика clamp/лимиты в module docs. Файлы только `ga_field.rs` +
   строка в `lib.rs`; не трогай docs/CHANGELOG/README/другие модули. Без
   зависимостей/unsafe, MSRV 1.70. Локально: rustfmt, `cargo test --lib
   ga_field::`, `cargo test --lib`, `cargo check`, `cargo clippy --lib
   --tests -- -D warnings`. Полные гейты не запускай. Отчёт по Agents.md с
   временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости.
- `GaField` без реальной валидации размеров/памяти/конечности, паника/overflow
  при больших dims/координатах, выборка «как-нибудь» без clamp/документации,
  аллокации в `sample_*`/`apply`.
- JSON без строгой проверки схемы/полей/длин/конечности или без round-trip.
- Тесты только на happy path; нет тестов на ошибки/границы/детерминизм;
  изменение файлов вне разрешённого объёма.

## Не-цели
- Доменная физика/кросс-доменные операторы (T-048/T-049 уже есть как PoC;
  волновая акустика/свет — позже); сериализация `GaField` в JSON; интеграция
  в `Value`/узлы/редактор (T-051); GPU/тайлы/параллелизм (T-052); UI.
