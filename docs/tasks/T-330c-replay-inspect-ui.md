# T-330c — QA-001c: Replay/QA панель в редакторе (inspect/verify/playback/diff)

Контекст: CJM-скоркарта: стадия 6 (ревью/плейтест) — нет UI replay.
`replay.rs` уже имеет `ReplayRecording` (OGON `3tone.qa.replay`), `Replayer`,
`verify_playback`, `diff`/`diff_exact`/`diff_with_tolerance`/`verify_equivalent`,
`ReplayDiff`; CLI `replay-inspect`/`replay-verify` есть. Нужно рабочее место QA
в редакторе (zero-soft-vendor, собственная система; только editor-файлы).

## Файлы (только editor)
- `3tone/examples/editor/replay_ui.rs` (новый, по образцу story/dcc/
  localization_ui)
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/lang.rs`
- `3tone/examples/editor/main.rs` (только `mod replay_ui;`)
Без правок `rust/src/**` (идут T-321a game, T-333a particles, T-324e ai,
T-325f physics, T-326h gltf, T-338b4 material_graph+lib, T-322a render),
docs, git. В editor не ломать существующие панели/workspaces (T-327b
localization_ui/app/model/lang/main, T-325d ragdoll, T-338c4 dcc rig).

## Задача
1. `ReplayUiState` в `replay_ui.rs`:
   - Загрузка проектной записи: `load_from_project(project_dir)` читает
     `<project>/saves/replay.ogon` (и опционально вторую запись для
     сравнения `<project>/saves/replay_b.ogon` или `replay.compare.ogon` —
     задокументируй; отсутствие второй не ошибка); лимит размера
     (MAX_REPLAY_SOURCE_BYTES), `ReplayRecording::from_ogon_str`, ошибки
     (нет файла/JSON/битый/лимит) в статус без паники; при ошибке
     предыдущая загруженная запись не затирается (транзакционно).
   - Inspect: metadata (title/window/version), frames/total_inputs/
     total_duration/determinism_hash, verify_playback результат,
     bounded список кадров (index, dt, inputs count, cursor/scroll/keys
     preview) со скроллом/лимитом строк; выбранный кадр: полный снимок
     ввода (keys/mouse/cursor/scroll/focused — по `InputSnapshot` API).
   - Playback preview через `Replayer`: play/pause/step/reset/seek по
     кадру (выбор кадра слайдером/кнопками), позиция/прогресс/elapsed/
     is_finished; ограниченный тик в update loop (как в других панелях —
     если есть безопасный механизм; не ломать производительность).
   - Diff: при наличии второй записи — `ReplayRecording::diff` (exact или
     tolerance? минимум exact + опционально tolerance-кнопка/режим):
     identical/divergence_count/первое расхождение (frame_index/kind/
     field/left/right) + bounded details, summary; ошибки diff → статус.
   - Экспорт/verify? минимум: кнопка Reload (перечитать файлы), кнопка
     Verify (verify_playback/verify_equivalent статус), Export отчёта
     (`saves/replay_report.txt`? не обязательно; если просто — атомарная
     запись текстового отчёта summary в `<project>/saves/replay_report.txt`
     с лимитом/ошибками в статус).
2. UI панель `Panel::Replay` (persisted id `editor.replay`, включить в
   Panel::ALL/названия/RU-EN, default layout Diagnostics workspace рядом с
   Localization/Inspector, не ломать 8 top-level workspace): секции
   Inspect/Playback/Diff, кнопки Load/Reload/Verify/Play/Step/Reset,
   выбор кадра, список расхождений, статус/ошибки, клиппинг/скролл,
   читаемость 1024×640 и 1280×800, draw_list.validate() ok.
3. Тесты в replay_ui.rs/model/app:
   - загрузка валидной OGON-записи из temp-проекта (создать
     `saves/replay.ogon` через `ReplayRecording::to_ogon_string` с
     несколькими кадрами/вводами), inspect-поля/список кадров/выбор;
   - отсутствующий/битый/JSON/oversized файл → статус-ошибка, прежняя
     запись сохранена;
   - playback step/advance/seek/reset/play-pause (детерминизм позиции);
   - diff: идентичные записи (identical), различающиеся (первое расхождение/
     details/tolerance-режим если есть), битая вторая → статус, не паника;
   - export отчёта (temp cleanup) при наличии project_dir / ошибка без него;
   - UI-отрисовка/клики/скролл/1024×640/1280×800/RU-EN, `draw_list.validate()`.
   `cargo test --example editor` все зелёные (~212+ существующих).
4. Проверки: `cargo test --example editor`, `cargo check --example editor`,
   `rustfmt --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO/новых allow; zero-deps; MSRV 1.70; safe Rust. Если
   общий lib временно ломается чужими WIP — проверь по фильтру ошибок и
   сообщи в отчёте. Живой визуал проверит владелец.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
