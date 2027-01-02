# T-324d — AI-001d: Perception + Utility AI (выбор действий) в ai.rs

Контекст: `ai.rs` имеет blackboard/BT (Sequence/Selector/.../FollowPath)/
steering; нет восприятия (зрение/слух) и utility-принятия решений для NPC.
Нужно аддитивно расширить `ai.rs` (zero-deps, детерминизм, лимиты, typed-
ошибки, тесты).

## Файлы (только этот)
- `3tone/rust/src/ai.rs`
Без правок lib.rs (T-331a занят), других rust/src (editor — T-332b),
docs, git.

## Задача
1. Восприятие:
   - `PerceptionConfig`/`Perception` (observer position/facing/range/
     half_fov_deg/лимиты) и `Stimulus`/`PerceivedTarget` (id/kind?,
     position, strength/radius, visibility); `sense(&self, observer,
     stimuli) -> Result<Vec<PerceivedTarget>, AiError>` — проверка
     дистанции, угла обзора (dot/fov cosine, facing normalize, fallback
     для нулевого), опционально LOS через `navgrid::NavGrid::line_of_sight`
     (если передана сетка/проекция), сортировка по distance/id (детермин.),
     finite/лимиты, ошибки NaN/Inf/negative range/fov.
   - `PerceptionMemory`/`remember(stimulus, time)`? опционально (краткая
     память с decay/лимитом) — если просто; минимум sense + приоритеты.
2. Utility AI:
   - `UtilityScore`/`UtilityAction { name/id, base_score, considerations:
     Vec<UtilityConsideration> }`; `UtilityConsideration` (blackboard key
     compare/range/linear curve (input/output points, clamp), optional
     weight/invert) → score 0..1; `UtilitySelector`/`UtilityBrain`: список
     действий с лимитами, `evaluate(&self, blackboard) -> Result<(...),
     AiError>` (score детерминированно, tie-break по action index/имени),
     `select`/`select_from_context`; validation (finite weights/curves/
     keys, непустые); ошибки типов/NaN/лимиты; тесты (weights, curve,
     clamp, missing keys, ties, NaN, пустой список, детерминизм).
   - Интеграция в BT: `BtNode::UtilitySelector`/или helper `BlindUtility`?
     Минимум отдельный `UtilityBrain` + возможность использовать выбранное
     действие в BT через blackboard (`Action::SetString`?) — если простое
     и не ломает существующее; покрой тестами.
   - Тесты: perception (fov/range/LOS?/sort/limits/ошибки), utility
     (scores/выбор/tie/limits/ошибки), детерминизм повторных вызовов,
     большие списки stimuli/actions в лимитах, finite на границах.
     Без unwrap/expect/panic/TODO/новых allow; zero-deps; MSRV 1.70; safe
     Rust.
3. Проверки: `cargo test --lib ai::`, `cargo test --lib navgrid::`,
   `cargo check`, `rustfmt --edition 2021 src\ai.rs`, clippy по ai.rs;
   полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
