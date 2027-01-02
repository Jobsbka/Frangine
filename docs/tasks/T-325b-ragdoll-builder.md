# T-325b — PHYS-003b: Ragdoll/articulated chain builder поверх physics.rs

Контекст: T-325a добавил `ConstraintKind::AngularLimit`/`AngularMotor` в
`physics.rs`; T-296a — `skeleton::MAX_JOINTS=256`; есть `character_controller`.
Нужен production-билдер ragdoll/articulated chain из скелета (или простого
описания) для ragdoll-физики персонажей и тестовых сцен (T-325 в
`docs/ROLES_CJM_GAPS.md`). Новый модуль `ragdoll.rs` + lib.rs (сейчас
lib.rs свободен).

## Файлы (только эти)
- `3tone/rust/src/ragdoll.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod ragdoll;`)
Без правок других rust/src (editor занят T-319a; physics.rs готов), docs, git.

## Задача
1. `ragdoll.rs`:
   - Типы: `RagdollConfig` (масштаб/масса на сустав/радиус/сплющивание/
     damping/restitution/лимиты), `RagdollError` (`Display`/`Error`:
     InvalidSkeleton/Empty/TooManyJoints/NonFinite/InvalidConfig/
     PhysicsError wrap/Unsupported...), `RagdollPart { joint_index,
     body: BodyHandle, half_extents/shape }`, `Ragdoll { world: PhysicsWorld,
     parts: Vec<RagdollPart>, constraints: Vec<ConstraintHandle>,
     root_joint? }`.
   - `Ragdoll::from_skeleton(skeleton: &SkeletonAsset, pose: &Pose, config:
     &RagdollConfig, world_config: WorldConfig?) -> Result<Ragdoll, ...>`:
     создать rigid bodies для суставов (Cuboid/Sphere по конфигу,
     позиции/ориентации из Pose world transforms / Motor; проверить API
     skeleton/pose), соединить parent-child constraints: Distance/Hinge
     anchor в joint + AngularLimit (cone/axis) по конфигу (разумные
     дефолты, ограничить углы [0,PI]); kinematic/static root опционально
     (зафиксировать корень или свободный ragdoll); массы/inertia finite,
     валидация/лимиты (MAX_JOINTS/MAX_CONSTRAINTS), детерминизм порядка
     (BTreeMap/индексы).
   - Управление: `step(dt)`/`step_fixed()` обёртки с валидацией/лимитами,
     `body_position/joint_position`, `reset_to_pose(pose)` (транзакционно
     вернуть позы/скорости), `apply_impulse_to_joint(index, impulse)`,
     `is_settled(threshold)` (опционально), `set_motor`/`set_root_kinematic`?
     (минимум: чтение/управление позициями/импульсами).
   - Тесты: скелет из 2-5 суставов (создать `SkeletonAsset`/`Pose` в тестах
     по существующему API), успешное создание: N тел/N constraints,
     валидация ошибок (пустой скелет/NaN config/слишком много/некорректный
     pose/лимиты), step_fixed детерминизм (два одинаковых ragdoll →
     одинаковые позиции/скорости), гравитация тянет вниз, ограничения
     удерживают цепочку (расстояния между суставами не разлетаются),
     apply_impulse меняет скорость, reset_to_pose возвращает позу/обнуляет
     скорости, kinematic root остаётся на месте, крайние dt/большие
     импульсы — finite без паник/NaN, лимиты. Без unwrap/expect/panic/TODO/
     новых allow; zero-deps; MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib ragdoll::`, `cargo test --lib physics::`,
   `cargo check`, `rustfmt --edition 2021 src\ragdoll.rs src\lib.rs`,
   clippy по своим файлам при возможности; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
