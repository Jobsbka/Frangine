# T-325f — PHYS-003f: SpringDistance constraint в physics.rs

Контекст: `physics.rs` имеет Distance/Hinge/AngularLimit/AngularMotor
+ ragdoll; нет мягких/пружинных связей (spring-damper). Нужно аддитивно
добавить `ConstraintKind::SpringDistance` (zero-deps, детерминизм, лимиты,
typed-ошибки, JSON round-trip, тесты).

## Файлы (только этот)
- `3tone/rust/src/physics.rs`
Без правок lib.rs/других rust/src (editor — T-338c4; gltf.rs — T-326g;
ai.rs — T-324e; material_graph.rs+lib.rs — T-338b4; main/plugin/
script_runtime — T-331b; PBR — T-323e), docs, git.

## Задача
1. `ConstraintKind::SpringDistance { rest_length: f32, stiffness: f32,
   damping: f32, max_force: f32 }` (или эквивалент; имена/JSON
   задокументируй):
   - валидация: rest_length >= 0 finite, stiffness >= 0 finite (0 =
     no force), damping >= 0 finite, max_force >= 0 finite/лимиты
     (`MAX_*` аналогично существующим); body_a/body_b/self/unknown как у
     других; одного тела/world-anchor поддержать (к world anchor пружина
     тянет body_a; body_b=None anchor_b world).
   - солвер в `solve_constraints`: сила/импульс вдоль линии anchor points
     `F = -k*(dist-rest) - d*rel_velocity_along` (или impulse form),
     clamp по max_force*h/MAX_SOLVER_IMPULSE, применяется к linear
     velocity (и при необходимости угловой через anchor offset как
     Distance? существующий Distance решает позиционно/импульсно — следуй
     стилю Distance/Hinge); no-op при stiffness=0/damping=0; kinematic/static
     корректно; детерминизм/стабильность на больших dt/силах; no NaN.
   - JSON encode/decode симметрично (строгие kind-specific поля, неизвестные
     kind/лишние/недостающие поля отвергаются); `ConstraintDesc`/API не
     ломать; `validate_constraint_desc`/Display/ошибки.
2. Тесты: валидация (отрицательные/NaN/Inf/max_force, тела/self/limits);
   пружина без damping колеблется около rest_length (энергия/амплитуда
   разумны, finite), с damping затухает к rest_length; stiffness=0 no-op;
   max_force ограничивает ускорение; world-anchor и два тела (импульсы
   противоположны/центр масс); большие dt/скорости finite; JSON round-trip
   + отказы; детерминизм; существующие 39+ тестов physics зелёные (включая
   ragdoll:: 27).
3. Проверки: `cargo test --lib physics::`, `cargo test --lib ragdoll::`,
   `cargo check`, `rustfmt --edition 2021 src\physics.rs`, clippy по
   physics.rs; полные гейты не запускать. Zero-deps, MSRV 1.70, safe Rust,
   без unwrap/expect/TODO/новых allow в production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
