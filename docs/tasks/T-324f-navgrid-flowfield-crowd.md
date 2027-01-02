# T-324f — AI-001f: NavGrid flow field + crowd steering поддержка

Контекст: `navgrid.rs` (T-324a) имеет A*/LOS/smoothing/distance_field
(4-связный BFS); `ai.rs` — steering/perception/utility. Для групп NPC/толпы
нужен детерминированный flow field к цели/нескольким целям (без A* на
каждого агента) и/или crowd local avoidance helper. Новый функционал в
`navgrid.rs` (zero-deps, лимиты, typed-ошибки, тесты).

## Файлы (только этот)
- `3tone/rust/src/navgrid.rs`
Без правок lib.rs/других rust/src (editor — T-325d; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; pack.rs/main.rs —
T-328c; audio_nodes/dsp — T-320e; replay.rs — T-330d; locale.rs — T-327c;
midi.rs — T-320f; gltf.rs — свободен), docs, git.

## Задача
1. В `navgrid.rs` аддитивно:
   - `FlowField`/`FlowFieldOptions { diagonal: bool, max_expansions?,
     default_cost? }`: построение детерминированного поля расстояний/
     направлений к цели/целям (`NavGrid::flow_field(goal, &options) ->
     Result<FlowField, NavError>` и/или `flow_field_to_any(goals, ...)`) по
     8-связности с запретом срезания углов (как A*), детерминированный
     порядок/tie-break; лимиты cells/expansions, ошибки (BlockedGoal/
     OutOfBounds/NoWalkableCell/Limit...).
   - `FlowField`: `direction_at(cell/world) -> Option<[f32;2]>` (нормализованный
     вектор к следующей клетке с лучшим расстоянием; для целевой клетки
     None/zero — зафиксируй), `next_cell(cell) -> Option<GridCoord>`,
     `distance_at(cell) -> Option<u32/f32>`, `is_empty`/stats;
     `sample_direction(world_point)` с проверкой границ/finite; helper
     `flow_path(start, max_steps?) -> Result<Vec<GridCoord>, NavError>` (идти
     по полю, детект циклов/лимит шагов, детерминизм; альтернатива A* для
     одного агента); `validate_flow_field(&FlowField)` (направления ведут к
     цели/уменьшают расстояние, finite/границы).
   - Crowd/agent helper (по желанию, если просто): `CrowdAgent { position,
     radius?, velocity? }` + `separate_agents(agents, max_neighbors/limit)
     -> Vec<[f32;2]>` детерминированная local separation steering (без
     O(n^2) при больших n? лимит/сетка или O(n^2) с max_agents limit —
     задокументируй), finite/limits; НЕ ломать ai.rs; можно оставить
     только flow field.
   - Тесты: flow field на карте со стенами/узким проходом (направления
     ведут к цели, нет corner-cutting, distance корректен), несколько
     целей/недостижимые клетки, blocked/out-of-bounds/limits/ошибки,
     flow_path идёт по полю и совпадает по длине/разумности с A*,
     детерминизм (повторное построение/направления бит-идентичны),
     большая карта 128×128, валидация, пустая/1×1 карта; существующие
     18+ тестов navgrid зелёные. Без unwrap/expect/panic/TODO/новых allow;
     zero-deps; MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib navgrid::`, `cargo test --lib ai::`,
   `cargo check`, `rustfmt --edition 2021 src\navgrid.rs`, clippy по
   navgrid.rs; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
