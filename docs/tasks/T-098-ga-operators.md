# T-098 — GA-операторы графа (уровни A/B/C)

Статус: ТЗ, часть 1 (PGA + typed `GaValue`); часть 2 (CGA-запросы) — после
T-090/T-091. Основание: `docs/ADR/ADR-016-ga-object-operator-architecture.md`
(D-016-04..07, D3), `docs/GA_ARCHITECTURE_REVIEW.md` §4,
`docs/GA_DIRECTIONS.md` §3.9.

## Что уже есть

В `nodes.rs` зарегистрированы (не ломать имена/семантику/JSON):
`GeometricProductPGA`, `WedgePGA`, `LeftContractionPGA`, `ReversePGA`,
`GradePGA`, `NormalizePGA`, `ConstructMotorPGA`, `VersorTransformPGA`,
`SlerpPGA`, `TransformPointPGA`, `ExtractPointPGA`, `GaFieldSample`,
`GaValueFromPga3d`, `GaValueToPga3d`, `GaFieldRole`, `ConstantMultivectorPGA`.
`NodeKernel::evaluate_node` умеет читать параметры узла; `Value::GaValue`
сериализуется в legacy schema 1 (`to_json_value`), поэтому descriptor/context
при JSON-round-trip через граф сейчас теряются. `runtime::Value` — общий
конверт графа; `NodeKernel` возвращает `Result<Vec<Value>, String>` —
строковая граница executor/редактора, не real-time контракт.

## Цель T-098 ч.1

Добавить типизированные GA-узлы поверх T-097 (`ga_field`) и T-083 (`ga.rs`),
сохранив обратную совместимость legacy-узлов и JSON графов:

1. **Typed `GaValue` в графе:**
   - новый вариант `Value::GaTyped(GaValue)` (или эквивалент) с JSON
     `{"type":"ga_typed","value": <schema-2>}` (строгий парсинг
     `GaValue::from_json_value`, schema 1 не менять); при необходимости
     `TypeRegistry`/конверсии `ga_value <-> ga_typed`;
   - узлы:
     - `GaValueTypedFromPga3d`: вход `pga3d`; параметры `role` (text),
       `algebra` (text, пока только `pga3d`), `geometry` (text),
       `grade_mask` (uint), `unit` (text), опционально `frame`/`unit_system`/
       `clock`/`time_ticks` (T-097 ч.2) — создаёт `GaValue::typed`;
     - `GaValueMapRole`: вход `ga_typed`/`ga_value`; параметр `role`;
       выход того же типа с сохранённым descriptor/context;
     - `MotorSandwichTyped`: входы motor/value; параметры `left_role`,
       `right_role`, `output_role`, `right_grade_mask`, выходной descriptor
       (`algebra`/`geometry`/`grade_mask`/`unit`); использует
       `MotorSandwichBinaryOperator`/`apply_binary_operator`; ошибки роли/
       алгебры/геометрии/града/контекста — до вычисления результата;
     - `GaValueToPga3d` уже есть — должен принимать оба варианта `value`
       (legacy `ga_value` и `ga_typed`) без изменения старого поведения.
2. **Geometry-узлы PGA (уровень B, на T-083):**
   - `PgaJoin`, `PgaMeet`;
   - `PgaPlaneFromPoints` (3 pga3d -> plane pga3d), `PgaLineFromPoints`
     (2 pga3d -> line), `PgaPointFromPlanes` (3 плоскости -> point);
   - `PgaPointPlaneSignedDistance` (point, plane -> number);
   - `PgaProjectPointToPlane` (point, plane -> point);
   - `PgaReflectPointAcrossPlane` (point, plane -> point);
   - `PgaRayPlaneIntersection` (origin vec3, direction vec3, plane pga3d ->
     number t или ошибка/промах по явному контракту; опционально output
     hit point), `PgaSegmentPlaneIntersection` (endpoints vec3, plane -> t
     в [0,1] или промах);
   - `PgaPointFromThreePlanes`/`PgaLinePlaneIntersection` при необходимости.
   Контракт параметров: `epsilon` (number, default из `ga::EPSILON`,
   только finite > 0); тип/число входов и выходов проверяются до вызова
   математики; ошибки математики оборачиваются читаемым сообщением с именем
   узла (русская граница UI-сообщения допустима, как в других узлах).
3. **Уровень C (CGA/домен) — часть 2, после T-090/T-091:**
   `CgaRaySphereIntersection`, `CgaRayPlaneIntersection`,
   `CgaSphereContainsPoint`, `SceneRayQuery` (если T-090 появится раньше —
   использовать `ga_scene`); доменные узлы акустики/света — после T-099.
   Не смешивать CGA-узлы с PGA-входами без явного адаптера/тега.

## Инварианты и границы

- Legacy-узлы и их JSON/параметры не менять; новые узлы — отдельные kind-имена.
- Никаких аллокаций/блокировок/паник сверх необходимого `Vec<Value>` на
  границе executor; внутри одного узла — только `Vec` результата (контракт
  `NodeKernel`); никаких `HashMap`/поиска по строкам внутри горячих циклов.
- Все входы валидируются: конечность, количество/типы/порты, роль,
  алгебра (только `pga3d` для PGA-узлов), geometry kind, grade mask,
  rank/epsilon; ошибка не оставляет частичных мутаций.
- `GaValue` schema 1 в `Value::GaValue` сохраняется байт-в-байт;
  `ga_typed` — отдельный тег со schema 2; неизвестные поля отклоняются.
- `NodeKernel`-граница остаётся строковой; типизированные ошибки
  (`GaError`, `GaFieldError`, `GaSceneError`) конвертируются в сообщение
  только на границе executor. В hot path рендера/аудио граф не используется.

## Тесты

- Для каждого нового узла: успех, неверное число входов, неверный тип
  входа/выхода, неверный параметр (роль/алгебра/геометрия/маска/epsilon),
  NaN/Inf/overflow, вырожденный случай (параллельные плоскости/нулевая
  длина/вырожденный луч), детерминизм.
- Согласованность с прямыми API: `PgaJoin/Meet/...` == `Pga3d::*`;
  `MotorSandwichTyped` == `MotorSandwichBinaryOperator`;
  `GaValueTypedFromPga3d` -> JSON round-trip -> `GaValue::from_json_value`
  сохраняет descriptor/context; legacy `ga_value` JSON round-trip не меняется.
- Executor: `run` и `run_parallel` дают одинаковый результат; `run_to`
  пропускает ненужные узлы; ошибка узла -> `ExecutionError` без паники.
- Регресс: существующие тесты `nodes::`/`runtime::` проходят без правок
  ожиданий (кроме обоснованного расширения enum `Value` в тестах).

## Файлы/проверки

`3tone/rust/src/nodes.rs`, `3tone/rust/src/runtime.rs` (Value/JSON/TypeRegistry
при необходимости), тесты в тех же файлах. Локально: `rustfmt --edition 2021`,
`cargo test --lib nodes::`, `cargo test --lib runtime::`,
`cargo clippy --lib --tests -- -D warnings` (по затронутым файлам). Полные
гейты — владелец в конце смены.
