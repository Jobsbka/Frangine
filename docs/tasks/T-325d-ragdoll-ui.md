# T-325d — PHYS-003d: Ragdoll preview/UI в Rigging workspace

Контекст: `ragdoll.rs` (T-325b/c/e): `Ragdoll::from_skeleton`/
`from_skeleton_with_overrides`, per-joint overrides, step_fixed, impulses,
reset_to_pose, snapshot/restore, OGON config/state (`3tone.physics.ragdoll`
/ `ragdoll_state`). В редакторе нет ragdoll-демо/превью. Нужно добавить
рабочий ragdoll-превью в Rigging workspace (T-325).

## Файлы (только editor)
- `3tone/examples/editor/rigging.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/lang.rs`
Без правок `rust/src/**` (другие агенты: ai.rs, physics.rs, material_graph.rs+
lib.rs, pack.rs/main.rs, audio_nodes/dsp, replay.rs, locale.rs, midi.rs),
docs, git. (T-338c4 изменения examples/editor/dcc.rs/app.rs/lang.rs уже
завершены — можно дополнять app.rs/lang.rs аккуратно, не ломая их.)

## Задача
1. В `rigging.rs`/модели:
   - `RagdollPreviewState`/аналог: `ragdoll: Option<Ragdoll>` (или
     конфиг+state), активность/playing, выбранный сустав, статус/ошибка,
     счётчики шагов/времени; `start_demo_ragdoll(&mut self, lang)`:
     построить skeleton/pose из текущего редакторского скелета (или
     демо-цепочки 2-4 суставов, как в DCC/rigging), `Ragdoll::from_skeleton`
     с дефолтным конфигом; ошибки (пустой/слишком много/lmit/PoseMismatch)
     в статус/лог без паники; `reset_ragdoll`, `step_ragdoll(dt)`/
     `step_ragdoll_fixed`, `apply_impulse_to_selected(impulse)`,
     `save_ragdoll_state/load` через OGON (`saves/ragdoll_state.ogon` или
     sidecar — атомарно; JSON reject/ошибки без мутации при ошибке),
     опционально save/load config; bounded статистика.
   - Превью: проекция тел/суставов ragdoll в 2D (использовать существующий
     механизм rigging preview/orthographic projection или простой
     projection like DCC) — позиции тел/суставов, связи, выбранный сустав;
     обновляется при step/reset/impulse.
2. UI Rigging workspace (RU/EN, читаемость, скролл/клиппинг 1024×640 и
   1280×800): секция Ragdoll: Start/Reset, Play/Step, импульс выбранному
   суставу (например +X/+Y/-X/-Y), Save/Load state, статус (шаги/суставы/
   тела), превью; существующие rigging-функции (skeleton/weights/preview/
   batch/undo) не ломать; draw_list.validate() ok.
3. Тесты в rigging.rs/app/model: demo ragdoll start/reset/step (позиции
   меняются гравитацией/импульсом, конечны, детерминизм повторного старта),
   save/load state round-trip + битый/JSON reject без мутации, ошибки
   конфигурации не паникуют, UI-отрисовка/клики/RU-EN/1024×640/1280×800;
   `cargo test --example editor` все зелёные (~212+).
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO/new allow; zero-deps; MSRV 1.70; safe Rust. Живой
   визуал проверит владелец.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
