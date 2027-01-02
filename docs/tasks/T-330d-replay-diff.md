# T-330d — QA-001d: сравнение/дифф реплеев (ReplayRecording diff) в replay.rs

Контекст: `replay.rs` (T-330a) и CLI inspect/verify (T-330b) умеют
парсить/валидировать/воспроизводить `ReplayRecording` (OGON `3tone.qa.replay`,
determinism_hash). Для QA-регрессий нужно сравнивать две записи (например,
эталон и новый прогон): первый кадр/событие расхождения, сводка, typed diff;
zero-deps, лимиты, тесты.

## Файлы (только этот)
- `3tone/rust/src/replay.rs`
Без правок lib.rs/других rust/src (editor — T-338c4; gltf.rs — T-326g;
ai.rs — T-324e; physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4;
main/plugin/script_runtime — T-331b; render/shader/platform_gl/headless/
material — T-323e), docs, git.

## Задача
1. Аддитивные типы/функции в `replay.rs`:
   - `ReplayFrameDiff`/`ReplayDiff` (например: identical: bool,
     frames_a/frames_b, common_frames, first_divergent_frame:
     Option<usize>, frame_reason (dt mismatch / input count/type/value
     mismatch / missing frame), duration_delta, hash_a/hash_b?; bounded
     details: первые N отличий/лимит, без гигантских Vec) и
     `ReplayRecording::diff(&self, other: &ReplayRecording) ->
     Result<ReplayDiff, ReplayError>` (или `compare_recordings`):
     валидировать обе записи (validate), сравнить кадры/поля детерминированно
     (порядок events/inputs, dt tolerance? точное сравнение или допуск
     параметром? сделай `diff_exact` и/или `diff_with_tolerance(dt_eps,
     coord_eps)` — finite/>=0 проверки; для exact — равенство битов/f32?
     используй частичное сравнение с NaN-отсутствием после validate).
   - `ReplayDiff::summary_string()`/`is_identical()`/`first_divergence()`
     (RU/EN? строки нейтральные или RU) для CLI/UI/тестов;
     `verify_equivalent(&self, other) -> Result<(), ReplayError>` (ошибка
     с typed/описательным сообщением при расхождении).
   - Опционально `ReplayRecording::subrange(start_frame, count) ->
     Result<ReplayRecording,...>` (для минимизации репро; копия кадров с
     лимитами) — если просто, с тестами.
   - Тесты: идентичные записи (diff identical, hash equal); разные dt;
     разные input события/значения/количество; разная длина (одна префикс
     другой); tolerance-режим (в пределах/вне); пустые записи; ошибки
     невалидных записей/NaN tolerance/лимиты; subrange (если делаешь);
     детерминизм; существующие 16+ тестов replay зелёные. Без unwrap/
     expect/panic/TODO/новых allow; zero-deps; MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib replay::`, `cargo test --bins` (34+),
   `cargo check`, `rustfmt --edition 2021 src\replay.rs`, clippy по replay.rs;
   полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
