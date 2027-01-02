# T-325a — PHYS-003a: угловые ограничения/моторы суставов в physics.rs

Контекст: `physics.rs` (детерминированный rigid-body солвер, Distance/Hinge
constraints, contacts, JSON round-trip, 130+ тестов) не умеет угловые
лимиты/моторы — из-за этого нет ragdoll/шарниров с ограничениями и
транспорта (см. `docs/ROLES_CJM_GAPS.md` T-325). Нужно аддитивно расширить
`physics.rs` угловыми constraint'ами с сохранением детерминизма/лимитов/
транзакционности/существующих тестов.

## Файлы (только этот)
- `3tone/rust/src/physics.rs`
Без правок других rust/src, editor (T-319a активен), docs, git.

## Задача
1. Расширить `ConstraintKind` (аддитивно; существующие Distance/Hinge не
   менять!):
   - `AngularLimit { axis_a: Vec3, axis_b: Vec3, min_angle: f32,
     max_angle: f32 }` (или эквивалент с осью в локальных пространствах
     тел; для body_b=None — ось в мире/локально body_a; угол — относительный
     поворот вокруг оси/конус; выбери ясную математику и задокументируй:
     например угол между axis_a в world (body_a.orientation*axis_a) и
     axis_b в world (world/body_b.orientation*axis_b), ограничение
     `min_angle <= angle <= max_angle`; min/max finite, 0<=min<=max<=PI;
     нулевые оси/NaN/Inf → InvalidConstraint; для body_b=None — ось
     мировая, ограничение угла axis_a к ней);
   - `AngularMotor { axis: Vec3, target_angular_velocity: f32,
     max_torque: f32 }` (ось в локальном/world пространстве body_a или
     между телами; finite, max_torque>=0; применяет момент к body_a (и
     противоположный к body_b, если есть), чтобы относительная угловая
     скорость по оси стремилась к target, ограниченный max_torque; при
     body_b=None — к world target).
   - Валидация в `validate_constraint_desc`, JSON encode/decode
     (`ConstraintKind` уже сериализуется — добавить новые варианты
     симметрично, обновить тесты round-trip/неизвестные kind/ошибки).
2. Солвер (`solve_constraints` и step pipeline):
   - детерминированная обработка новых constraint'ов в стабильном порядке
     (BTreeMap порядок), те же лимиты импульсов/итерации/демпфирование;
     угловые импульсы применяются к `angular_velocity` с учётом
     inverse inertia (world/local корректно; без NaN/Inf; проверить
     stability при высоких скоростях/малых dt);
   - AngularLimit: если угол вне [min,max] — корректирующий момент/импульс
     (Baumgarte/erp, clamp) возвращает в диапазон; если внутри — не
     трогает; no-op для kinematic/static тел; при body_b=None работает
     относительно world; без «взрыва» импульсов (clamp);
   - AngularMotor: стремится к target angular velocity вокруг оси с
     ограничением max_torque*dt/импульса; не переворачивает/не создаёт
     NaN; комбинируется с Distance/Hinge;
   - `PhysicsWorld::step_fixed/step` детерминизм (повторный прогон
     одинаковых сцен даёт одинаковые позиции/скорости/ориентации),
     транзакционность при ошибках конфигурации/шага (как сейчас).
   - Публичные getters/методы не ломать; при необходимости добавить
     helper для создания/чтения (ConstraintDesc уже публичный).
3. Тесты (в physics.rs):
   - валидация новых constraint'ов (NaN/Inf/нулевые оси/min>max/выход за
     PI/отрицательный max_torque/отсутствующие тела/self);
   - AngularLimit: маятник/тело выходит за предел и ограничивается
     (угол в пределах + допуск, энергия/скорость не растут бесконечно),
     внутри диапазона не влияет, world-anchor и два тела, kinematic
     игнорируется, детерминизм, step report/ограничения;
   - AngularMotor: разгоняет вращение к target с ограничением max_torque
     (не превышает target/ускорение ограничено), zero torque no-op,
     два тела противоположные моменты (сохранение момента импульса
     приблизительно), world-anchor, NaN/overflow защита;
   - JSON round-trip новых вариантов, неизвестный kind отвергается,
     существующие тесты Distance/Hinge/contacts/JSON зелёные;
   - стресс: много constraint'ов/большие dt/скорости — finite, без
     паник/NaN; лимиты `MAX_CONSTRAINTS` сохраняются.
   Без unwrap/expect/panic/TODO/новых allow в production-коде; zero-deps;
   MSRV 1.70; safe Rust.
4. Проверки: `cargo test --lib physics::`, `cargo check`, `rustfmt
   --edition 2021 src\physics.rs`, clippy по physics.rs при возможности;
   полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (например ragdoll-билдер —
следующая T-325b). Без коммитов/push.
