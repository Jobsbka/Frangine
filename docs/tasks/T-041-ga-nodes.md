# T-041 — GA-узлы графа и Value/сериализация

Статус: done (принято 29.12.2026 после локальных проверок/ревью; полные
гейты — в конце смены). P0 (центральный матаппарат).
Получено: 2026-12-29 23:46 GMT+3. Возвращено: 2026-12-29 23:48 GMT+3.
Длительность (факт): 2 мин.
Результат: `Value::Pga3d`/`Value::Motor` с тегированным JSON (16 finite f32,
строгая валидация, Motor через `from_multivector`), 12 ядер
(`ConstantMultivectorPGA`, `GeometricProductPGA`, `WedgePGA`,
`LeftContractionPGA`, `ReversePGA`, `GradePGA`, `NormalizePGA`,
`ConstructMotorPGA`, `VersorTransformPGA`, `SlerpPGA`, `TransformPointPGA`,
`ExtractPointPGA`), регистрация в core kernels, JSON/Graph round-trip и
error-тесты; локально `cargo test --lib` — 191 passed.
Зависит от T-040 (`ga.rs`). Основание: `docs/ADR/ADR-011-geometric-algebra.md`,
легаси `nodes/mathn/ga_nodes.hpp`.

## Цель
Сделать GA-мультивекторы и моторы первоклассными значениями графа 3Tone:
`Value`, строгий JSON-параметр, узлы-ядра, регистрация и тесты. Это первый шаг
к тому, чтобы свет/звук/меши/анимация/редактор работали через GA внутри графа.

## Объём (production-grade)
1. **Value (`runtime.rs`)**:
   - Варианты `Value::Pga3d(Pga3d)` (type_name `"pga3d"`) и
     `Value::Motor(Motor)` (type_name `"motor"`). При необходимости (если
     несложно и чисто) также GA-типы для других сигнатур не добавлять без
     потребителя — фокус на PGA3D/Motor; API должен позволять расширение.
   - `to_json_value`: тегированный объект `{"type":"pga3d","value":[...16 f32...]}`
     (числа finite; для Motor — его коэффициенты; при декодировании проверить
     через `Motor::from_multivector` либо сохранить как валидный мотор и
     отклонять невалидные/NaN).
   - `from_json_value`: строгая проверка длины массива 16, типов, конечности
     (используй `Pga3d::from_coefficients`/`Motor::from_multivector`), понятные
     ошибки `JsonError`.
   - Обновить `type_name`, `Value::PartialEq`, любые матчи по `Value` в коде,
     которые станут не-exhaustive (скомпилируется — проверь `cargo check`).
2. **Узлы-ядра (`nodes.rs`, регистрируются в `register_core_kernels_with_types`)**:
   - `ConstantMultivectorPGA`: 0 входов, 1 выход `"pga3d"`, параметр
     `value: Value::Pga3d` (или `coeffs` через value) — обязателен, проверка.
   - `GeometricProductPGA`: 2 `"pga3d"` → 1 `"pga3d"`; ошибки domain -> kernel error.
   - `WedgePGA`: 2 → 1.
   - `LeftContractionPGA`, `ReversePGA`, `GradePGA` (параметр grade int 0..=4),
     `NormalizePGA` (0/1 вход?) — по возможности; как минимум Reverse/LeftContraction
     полезны и хорошо тестируются.
   - `ConstructMotorPGA`: входы `"vec3"` axis, `"number"` angle, `"vec3"`
     translation → выход `"motor"`; ошибки (нулевая ось, NaN) -> kernel error.
   - `VersorTransformPGA`: входы `"motor"`, `"pga3d"` → `"pga3d"` (сэндвич).
   - `SlerpPGA`: входы `"motor"`, `"motor"`, `"number"` → `"motor"`.
   - `TransformPointPGA`: входы `"motor"`, `"vec3"` → `"vec3"` (apply_point).
   - `ExtractPointPGA`: `"pga3d"` (точка-тривектор) → `"vec3"`; ошибки w≈0.
   - (опционально, если чисто) CGA/GA11-варианты не обязательны; не делай
     заглушек.
3. **Сериализация графа**: узлы с параметрами `Value::Pga3d`/`Value::Motor`
   должны проходить `Graph::to_json` → `Graph::from_json` (params сериализуются
   через Value); добавить тест round-trip; проверить, что `validate-graph`/
   `run-graph` CLI не падают на таких графах (локально).
4. **Тесты**:
   - JSON round-trip Value::Pga3d/Motor, отказ на неверной длине/типах/NaN/
     невалидном моторе;
   - узлы: Constant+GeometricProduct (e1*e2=e12), Wedge (e1^e2=e12, e2^e1=-e12),
     ConstructMotorPGA + TransformPointPGA (поворот 90° вокруг Z / перенос),
     VersorTransformPGA, SlerpPGA (t=0/t=1), ExtractPointPGA, ошибки типов
     входов/NaN/нулевой оси/неверного grade;
   - регистрация kind-уровневых ядер и исполнение через `Executor`.
5. **Файлы**: `runtime.rs`, `nodes.rs`, при необходимости `types.rs` (только
   если конверсии), `lib.rs` менять не нужно (ga уже экспортирован). Не трогай
   docs/CHANGELOG/README, main.rs, assets.rs, audio*, render/platform. Без
   зависимостей/unsafe, MSRV 1.70, локальные проверки: rustfmt изменённых
   файлов, `cargo test --lib` (или целевые модули + runtime/nodes/ga),
   `cargo check`. Не делай commit. Отчёт по Agents.md с временем.

## Не-цели
- Миграция spatial/рендера/мешей на GA (T-042/T-044/T-045); DSL/редактор
  (T-046); конверсии math.rs↔GA (T-043).

## Критерии приёмки
- Строгое ревью владельца: типизированные ошибки, отсутствие `unwrap()` в
  библиотечном коде, отсутствие игрушечных/дублирующих путей, корректные
  типы портов и JSON.
