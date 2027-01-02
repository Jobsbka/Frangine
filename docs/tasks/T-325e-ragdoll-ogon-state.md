# T-325e — PHYS-003e: OGON-сохранение конфигурации/состояния ragdoll

Контекст: `ragdoll.rs` (T-325b/c) умеет строить ragdoll из SkeletonAsset+
Pose, per-joint overrides, step_fixed/reset/impulses; конфигурация/состояние
не сериализуются. Нужно сохранять/загружать ragdoll-сцену/состояние в
строгий OGON для сохранений/редактора/тестов (zero-deps, лимиты, typed-
ошибки).

## Файлы (только этот)
- `3tone/rust/src/ragdoll.rs`
Без правок lib.rs/других rust/src (editor — T-319b; ga_dcc.rs — T-338c3),
docs, git.

## Задача
1. В `ragdoll.rs` добавить аддитивно:
   - `RagdollConfig` + `JointRagdollOverride`/`JointShapeOverride` OGON
     кодек: `to_ogon_document/from_ogon_document`/`to_ogon_string/
     from_ogon_str` (format `"3tone.physics.ragdoll"`, schema 1; все поля
     config/overrides, canonical/детерминизм, JSON reject, strict ошибки/
     лимиты/NaN/диапазоны/неизвестные поля; `BTreeMap` overrides
     round-trip).
   - `RagdollState`/снимок состояния: части (joint_index/body handle?
     handles не сериализуемы стабильно — сохраняй по joint_index),
     позиции/orientation(Quat)/linear/angular velocity/массы/формы/
     constraints summary?/root pin; методы `Ragdoll::snapshot_state() ->
     RagdollState` и `Ragdoll::restore_state(&mut self, &RagdollState) ->
     Result<...>` (транзакционно: применить к существующим телам или
     пересобрать с валидацией; не ломать handle/parts mapping, ошибки
     индексов/NaN/limits без частичной мутации); OGON save/load состояния
     (`format "3tone.physics.ragdoll_state"`, schema 1, round-trip,
     детерминизм; сохранение/загрузка в паре с конфигом? опционально
     helper `save_to_ogon`/`load_from_ogon`).
   - Тесты: config/overrides OGON round-trip/JSON reject/ошибки/limits;
     snapshot→restore после шагов симуляции (позиции/скорости/orientation
     совпадают; продолжение симуляции детерминировано совпадает с
     контрольным прогоном), restore с неверными индексами/NaN/размером
     → ошибка без мутации, OGON state round-trip, существующие 19+ тестов
     ragdoll зелёные; без unwrap/expect/panic/TODO/новых allow; zero-deps;
     MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib ragdoll::`, `cargo test --lib physics::`,
   `cargo check`, `rustfmt --edition 2021 src\ragdoll.rs`, clippy по
   ragdoll.rs; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
