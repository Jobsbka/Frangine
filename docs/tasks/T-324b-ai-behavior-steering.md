# T-324b — AI-001b: Behavior Tree + steering core (поверх NavGrid/T-324a)

Контекст: T-324a дал детерминированный навигационный `navgrid.rs`. В
`docs/ROLES_CJM_GAPS.md` (T-324) нет AI: поведения NPC, blackboard,
steering, perception. Нужен production-фундамент в новом модуле `ai.rs`
(zero-deps, детерминизм, лимиты, typed-ошибки, тесты).

## Файлы (только эти)
- `3tone/rust/src/ai.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod ai;`)
Без правок других rust/src (material/shader заняты T-323a; editor —
T-317b; asset_pipeline/ga_dcc/pack/ui_dock — clippy-агент), docs, git.

## Задача
1. `ai.rs`:
   - Blackboard: детерминированный `BTreeMap<String, AiValue>` (Bool/Int/
     Float/[f32;2]/[f32;3]/String? — выбери минимально нужное; finite
     проверки; лимит ключей/длин), `get/set/remove/contains`, ошибки
     типов/лимитов; typed `AiError` (`Display`/`Error`: InvalidTree,
     TooDeep, TooManyNodes/Keys, MissingKey, TypeMismatch, NonFinite,
     InvalidParameter, LimitExceeded).
   - Behavior Tree: узлы (enum/структура) `Sequence`, `Selector`,
     `Parallel?` (опционально), `Invert`, `Succeed`, `Fail`, `Repeat
     {count}`, `Cooldown {seconds}`, `Condition` (предикат по blackboard/
     callback? без замыканий в данных — простой `Compare {key, op, value}`),
     `Action` (встроенные действия: SetBlackboard, MoveTo (steering/
     waypoint?), Wait {seconds}, Log?; лучше `Action` как enum простых
     детерминированных действий + возможность пользовательских через
     trait? Держи просто и тестируемо: `SetBool/SetFloat/MoveToward`?).
     Tree validation (лимиты глубины/узлов, непустые дети, count>0,
     cooldown finite/>=0), `tick(&mut self, blackboard, delta) -> Result<
     Status, AiError>` (`Success`/`Failure`/`Running`), корректная
     семантика Running/повторного tick (Sequence/Selector продолжают с
     текущего ребёнка? или детерминированный сброс на каждый tick —
     зафиксируй контракт и покрой тестами; cooldown по накопленному
     времени; Repeat count), детерминированный порядок, без рекурсивного
     переполнения стека (лимит глубины) / без паник.
   - Steering: `SteeringAgent` или чистые функции `seek(current,
     target, max_speed)`, `flee`, `arrive(current, target, max_speed,
     slow_radius)`, `wander` (детерминированный seed/PRNG? без rand:
     детерминированный xorshift/LCG state в агенте), `separation`/
     `avoidance` (простые), `integrate(position, velocity, accel, max_speed,
     dt)` с клампами/finite-проверками; typed errors на NaN/Inf/отрицательный
     dt/нулевой радиус; тесты (seek/arrive замедление, flee, max_speed,
     integrate clamp, determinism, границы).
   - Интеграция с `navgrid::NavGrid` (по желанию, если просто):
     `follow_path(agent, path: &[[f32;2]], ...)` — следующий waypoint/
     steering; не обязательно, но полезно; не ломать navgrid API.
   - Тесты: дерево (Sequence прерывается на Failure, Selector на Success,
     Invert, Repeat, Cooldown, Running состояние, вложенность), валидация
     (пустые дети, слишком глубоко/много узлов, NaN cooldown, count=0),
     blackboard (типы/лимиты/NaN), steering формулы/края, детерминизм
     повторных прогонов, отсутствие panic на больших/некорректных входах.
     Без unwrap/expect/panic/TODO/новых allow в библиотечном коде.
2. Проверки: `cargo test --lib ai::`, `cargo check`, `rustfmt --edition
   2021 src\ai.rs src\lib.rs`, clippy по своим файлам при возможности;
   полные гейты не запускать. Zero-deps, MSRV 1.70, safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
