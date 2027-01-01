# T-324a — AI-001a: детерминированный NavGrid / pathfinding core

Контекст: по `docs/ROLES_CJM_GAPS.md` (T-324 P1) в движке нет AI/навигации:
ни навмеша, ни pathfinding, ни поведения NPC. Нужен production-фундамент
навигации в новом модуле (без зависимостей, детерминированный, с лимитами и
typed-ошибками). Поведение NPC/behavior tree — следующими задачами (T-324b+).

## Файлы (только эти)
- `3tone/rust/src/navgrid.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod navgrid;`)
Без правок других rust/src, editor, docs, git. (T-303h работает в
platform_simd/runtime/cpu_simd/registry; T-338a2 — в examples/editor/*.)

## Задача
1. `navgrid.rs`:
   - Типы: `GridPoint`/`GridCoord { x: u32, y: u32 }`, `NavPoint { x: f32, y: f32 }`/
     `[f32;2]` (или `[f32;3]` с высотой? выбери 2D-план + опционально
     height в комментариях; для 3D локаций достаточно 2D-проекции XZ/XY —
     зафиксируй конвенцию), `Cell` (Walkable/Blocked), `NavGridConfig`
     (origin, cell_size > 0 finite, width/height limits), `NavGrid` (cells,
     config), `PathLimits` (max expansions/iterations/path length),
     `NavError` typed (`Display`/`Error`: InvalidConfig, NonFinite, Limit,
     OutOfBounds, Unreachable, BlockedStartGoal, NoWalkableCell, ...).
   - Построение: `NavGrid::new(config)`, `set_walkable/blocked`, `from_fn`,
     `from_mask` (строки/байты), валидация NaN/Inf/лимитов (MAX_CELLS,
     MAX_DIM, cell_size bounds); world<->grid conversion с проверкой
     границ/конечности; `nearest_walkable(world, max_radius)` детерминированный
     поиск (BFS/кольца с tie-break).
   - Поиск пути: A* по 4/8 соседям (8-связность с запретом среза углов
     corner-cutting), детерминированные tie-break (f, затем h, затем
     координата), бинарная куча без аллокаций на узел? (Vec с capacity по
     лимиту), лимит expansions/iterations -> typed `Limit`/`Unreachable`;
     возврат сглаженного/несглаженного пути (`PathResult` с waypoints,
     expanded_nodes, cost); `find_path(start, goal, limits)` и
     `find_path_cells`; `line_of_sight(a, b)` (Bresenham/supercover без
     срезания углов); `smooth_path` (line-of-sight string pulling,
     детерминированно); `path_cost`; `validate_path` (непрерывность,
     walkable cells, границы).
   - Flow field? Опционально `distance_field`/`flow_field` BFS от цели
     (детерминированный, лимиты) — полезно для crowd; если время позволяет.
   - Тесты: конфиг/лимиты/NaN/Inf/нули/переполнения; 4/8-связность, запрет
     corner cutting, стены/узкие проходы, start/goal blocked/out of bounds,
     unreachable, nearest_walkable tie-break, line_of_sight (стены/диагонали),
     smoothing сохраняет проходимость/снижает waypoints, детерминизм
     (повторные вызовы байт-идентичны), limits (expansions), большая карта
     (например 128×128) без паники/зависания, пустая/1×1 карта.
     Без unwrap/expect/panic в библиотечном коде; zero-deps; MSRV 1.70;
     safe Rust; без новых allow.
2. Проверки: `cargo test --lib navgrid::`, `cargo test --lib ogon::` (не
   обязательно), `cargo check`, `rustfmt --edition 2021 src\navgrid.rs
   src\lib.rs`; clippy по своим файлам при возможности; полные гейты не
   запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
