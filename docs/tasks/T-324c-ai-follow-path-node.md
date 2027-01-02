# T-324c — AI-001c: FollowPath/NavGrid BT-узел и путь в blackboard (ai.rs)

Контекст: T-324a дал `navgrid.rs` (NavGrid/A*/smoothing/follow_path?),
T-324b — `ai.rs` (BehaviorTree/Blackboard/steering/`follow_path`/
`follow_nav_points`). В BT нет узла следования по пути из blackboard;
нужно связать navigation + BT, сохранив zero-deps/детерминизм/лимиты.

## Файлы (только этот)
- `3tone/rust/src/ai.rs`
Без правок lib.rs (T-332a активен), других rust/src (editor — T-290b),
docs, git.

## Задача
1. Расширить blackboard/BT аддитивно:
   - `AiValue::Path(Vec<[f32;2]>)` (или `Vec<NavPoint>`) — валидация
     finite/лимит точек (`MAX_PATH_POINTS`, разумный); getter
     `get_path`/setter `set_path`; сериализация/клонирование/сравнение
     (blackboard уже derive PartialEq? проверить).
   - `BtNode::FollowPath { path_key: String, position_key: String (Vec2),
     velocity_key: String (Vec2), max_speed: f32, arrival_radius: f32,
     waypoint_radius: f32? }` (Action-узел или отдельный вариант):
     при tick читает путь/позицию/скорость, вызывает существующий
     `follow_path`/`follow_nav_points` (steering к следующему waypoint),
     обновляет position/velocity в blackboard; `Running` пока путь не
     пройден, `Success` по достижении конца/радиуса, `Failure` при
     отсутствии/пустом пути/ошибке типов (либо typed AiError?
     зафиксируй контракт: ошибки конфигурации при validate, runtime
     отсутствие ключа → Failure/typed); детерминизм, лимиты, финитные
     проверки; потребление/сброс пути при Success (или сохранение —
     задокументируй).
   - Валидация дерева (`BehaviorTree::new/validate`): path_key/
     position_key/velocity_key не пустые/лимит, max_speed>0 finite,
     arrival_radius>=0 finite, waypoint_radius>0; глубина/узлы как раньше.
   - Тесты: BT с FollowPath по пути из 2-3 точек (смена waypoint,
     Running→Success, скорость/позиция обновляются детерминированно),
     пустой путь/нет ключа/неверный тип/нулевая скорость/NaN/лимит
     точек (`set_path` ошибка), validate ошибки, комбинация с Sequence/
     Cooldown, детерминизм повторного прогона, большие dt/пути finite.
     Без unwrap/expect/panic/TODO/новых allow; zero-deps; MSRV 1.70; safe
     Rust.
2. Проверки: `cargo test --lib ai::`, `cargo test --lib navgrid::`,
   `cargo check`, `rustfmt --edition 2021 src\ai.rs`, clippy по ai.rs;
   полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
