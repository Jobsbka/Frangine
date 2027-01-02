# T-338c3 — GA-DCC-003c: DccRig OGON-сериализация + IK-помощник

Контекст: T-338c1 добавил `DccRig` (auto_bind/from_explicit/weights/
fingerprint/deform), T-338c2 — rig UI в редакторе, но rig/веса только
in-memory (не сохраняются в проект). Нужно сохранить rig в OGON и добавить
удобный IK-помощник поверх `ik_chain.rs` для будущих контроллеров.

## Файлы (только этот)
- `3tone/rust/src/ga_dcc.rs`
Без правок lib.rs/других rust/src (editor — T-319b; ragdoll.rs — T-325e),
docs, git.

## Задача
1. OGON-кодек `DccRig`:
   - `DccRig::to_ogon_string(&self) -> Result<String, DccRigError>` /
     `from_ogon_str(text: &str) -> Result<DccRig, DccRigError>` (строгий
     `OgonDocument`, format `"3tone.ga.dcc.rig"`, schema `"1"`, canonical
     детерминированный вывод; JSON reject; `@DccRig` с
     joint_count/vertex_count/bind_mesh_fingerprint/weights: на каждую
     вершину до 8 пар joint/weight (или canonical SkinWeights поля),
     конечность/диапазоны/валидация SkinWeights, лимиты размера/вершин/
     joint<=MAX_JOINTS, дубликаты/битые ID/неизвестные поля/узлы → typed
     ошибки; round-trip точно сохраняет веса/fingerprint/счётчики;
     `from_ogon_str` проверяет fingerprint/limits и возвращает полностью
     валидный DccRig; без unwrap/expect/panic/TODO/новых allow; zero-deps;
     MSRV 1.70; safe Rust).
   - Тесты: round-trip auto_bind/from_explicit, canonical/детерминизм,
     JSON reject/битые/лимиты/NaN/неверные типы/лишние узлы, большой rig
     в лимитах; существующие 34+ теста ga_dcc зелёные.
2. IK-помощник (если просто и надёжно; иначе задокументировать в отчёте):
   - `solve_ik_pose(skeleton: &SkeletonAsset, base_pose: &Pose, chain:
     &[usize]/joint indices, target: [f32;3], pole: Option<[f32;3]>,
     iteration/tolerance limits) -> Result<Pose, ...>`: собрать `IkChain`
     из `ik_chain.rs` (позиции/длины из skeleton/pose, target/pole/limits),
     решить (TwoBoneAnalytic/Fabrik/Ccd по длине), записать локальные
     трансформы в Pose (через существующие API Pose/Motor), вернуть новый
     Pose без мутации base; валидация индексов/конечности/лимитов; ошибки
     typed; тесты: 2-3 суставная цепочка, достижимая цель (конец цепочки в
     пределах tolerance), недостижимая (вытянута/честно), pole, ошибки
     индексов/NaN; если API ik_chain/skeleton не позволяет чисто записать
     Pose — задокументируй и оставь только OGON-кодек (не заглушку).
3. Проверки: `cargo test --lib ga_dcc::`, `cargo test --lib ik_chain::`,
   `cargo test --lib skinning::`, `cargo check`, `rustfmt --edition 2021
   src\ga_dcc.rs`, clippy по ga_dcc.rs; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (UI save/load — следующая задача).
Без коммитов/push.
