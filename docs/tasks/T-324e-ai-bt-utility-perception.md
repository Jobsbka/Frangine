# T-324e — AI-001e: BT-узлы Utility/Perception и выбор цели в ai.rs

Контекст: `ai.rs` уже имеет BehaviorTree/Blackboard/steering/FollowPath,
Perception (range/FOV/LOS/memory) и UtilityBrain (`evaluate/select/
select_to_blackboard`), но в BT нет узлов для Utility-выбора и проверки
восприятия. Нужно аддитивно связать их в BT (zero-deps, лимиты,
детерминизм, тесты).

## Файлы (только этот)
- `3tone/rust/src/ai.rs`
Без правок lib.rs/других rust/src (editor — T-338c4; gltf.rs — T-326g;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; main/plugin/
script_runtime — T-331b; PBR — T-323e), docs, git.

## Задача
1. `BtNode::UtilitySelect { brain: UtilityBrain (или Arc/Box? — Clone),
   selected_action_key: String, selected_score_key: Option<String>,
   fallback: UtilitySelectFallback? (Failure/Success) }`:
   - валидация в `BehaviorTree::new/validate`: brain валиден (использовать
     существующие validate/методы), ключи не пустые/лимит, конфликты?
   - tick: `brain.select(&blackboard)`/аналогично; пишет выбранный
     индекс/имя действия в blackboard (Int/String — зафиксируй контракт),
     опционально score; возвращает Success (действие выбрано) или Failure
     при пустом/ошибке (typed AiError при runtime ошибке типа/ключа?
     консистентно с другими узлами); детерминизм; Running не нужен.
   - `BtNode::Perceive { stimuli_key? }` — Perception требует stimuli/
     observer извне; простой вариант: `PerceiveAny { config: PerceptionConfig,
     observer_key: String, stimuli_key? — blackboard не хранит Stimulus?
     Можно добавить AiValue::Stimuli(Vec<Stimulus>) с валидацией/лимитом и
     ключи observer/stimuli, писать результат (bool/список id) в
     target_key; или проще `PerceiveAny` по blackboard Vec2 target? }`:
     выбери минимальный работоспособный контракт: добавить
     `AiValue::Stimuli(Vec<Stimulus>)` (лимит), ключи observer/stimuli/
     output_key; tick вызывает Perception::sense (опционально с NavGrid?
     без сетки), пишет Bool/Int (has_target/count) или список id, возвращает
     Success если есть цель в поле зрения, Failure иначе; ошибки/limits без
     паники; тесты.
2. Не ломать существующие варианты BtNode/AiValue (match/валидация/
   сериализация/compare/type_name); обновить `validate`, `reset`, `tick`,
   `type_name`/любые exhaustive matches в ai.rs; лимиты глубины/узлов
   сохранить.
3. Тесты: UtilitySelect выбирает действие и пишет индекс/score/имя;
   комбинация Sequence(PerceiveAny, UtilitySelect, FollowPath); пустой
   список/ошибки/limits/NaN; восприятие с FOV/range/LOS? (если без сетки —
   range/FOV), observer/stimuli/output keys, отсутствие/неверный тип ключа;
   детерминизм; существующие 39+ тестов ai зелёные.
4. Проверки: `cargo test --lib ai::`, `cargo test --lib navgrid::`,
   `cargo check`, `rustfmt --edition 2021 src\ai.rs`, clippy по ai.rs;
   полные гейты не запускать. Zero-deps, MSRV 1.70, safe Rust, без
   unwrap/expect/TODO/новых allow в production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
