# T-321b — PLAY-002: Play/Test-режим в редакторе (PlaytestRunner UI, ввод, save/load)

Контекст: CJM-скоркарта: стадия 5 (итерация/предпросмотр) — нет Play/Test
режима; стадия 4 — сохранения игры. `game.rs` (T-321a) уже имеет OGON
`Scene` (`3tone.game.scene`), `PlaytestState` (`3tone.game.save`),
`PlaytestRunner` (`new/step_fixed/snapshot/restore`, velocity объектов,
детерминизм) и сохранение/загрузку файлов. Нужен рабочий Play/Test-режим
в редакторе на базе этого ядра (editor-only, zero-soft-vendor).

## Файлы (только editor)
- `3tone/examples/editor/playtest_ui.rs` (новый)
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/lang.rs`
- `3tone/examples/editor/main.rs` (только `mod playtest_ui;`)
Без правок `rust/src/**` (идут T-333a particles, T-324e ai, T-325f
physics, T-326h gltf, T-338b4 material_graph+lib, T-320h midi), docs, git.
Не ломать существующие панели/workspaces (T-327b localization_ui, T-330c
replay_ui, T-325d ragdoll, T-338c4 dcc rig) и 8 top-level workspace.

## Задача
1. Изучить `game.rs` (Scene/GameObject/Transform2D/PlaytestRunner/
   PlaytestState/SceneError/OGON/файлы), `examples/editor/app.rs`
   (глобальный update loop/ввод/клавиши/отрисовка панелей/overlay),
   `model.rs` (Panel/EditorModel/Workspace), `localization_ui.rs`/
   `replay_ui.rs` (образцы панелей), `lang.rs`.
2. `PlaytestUiState` в `playtest_ui.rs`:
   - Загрузка сцены: `<project>/scenes/game.ogon` через
     `Scene::from_ogon_string`/load (лимит размера, JSON/битый/отсутствует
     → статус-ошибка без паники; при ошибке текущая сцена/сессия не
     затирается — транзакционно). Если файла нет — понятная ошибка или
     демо-сцена? Минимум: кнопка «Новая демо-сцена» создаёт детерминированную
     2D-сцену (2-3 объекта с velocity/именами) через `Scene` API и позволяет
     сразу нажать Play (не мутируя файл без Save).
   - Сессия `PlaytestRunner`: start/stop/pause/resume, step (фиксированный
     dt, напр. 1/60 или выбранный из пресетов), tick(dt) в update loop
     (аккумулятор фиксированного шага с ограничением шагов за кадр,
     детерминизм; в паузе не тикает), время/шаги/число объектов/выбранный
     объект, ошибки (NaN dt/лимиты) в статус.
   - Ввод в Play-режиме: стрелки/WASD меняют velocity выбранного/управляемого
     объекта (или заданное ускорение/импульс) с проверкой finite/лимитов;
     клавиши не должны ломать обычные hotkeys редактора вне Play-режима
     (в Play-режиме перехват/приоритет, Esc — выход/пауза, задокументируй).
   - Save/Load состояния: `saves/playtest.ogon` через `PlaytestState::
     to_ogon_string/from_ogon_string` (или готовые методы game.rs),
     атомарная запись temp+rename, лимит размера, ошибки/JSON/битый → статус
     без мутации текущей сессии; загрузка восстанавливает сцену/время/шаги
     и продолжает симуляцию детерминированно. Отдельно Save/Load сцены
     `scenes/game.ogon` (OGON Scene) — кнопки, ошибки в статус.
   - Превью: 2D-проекция объектов сцены (позиции/размер/имена/выбранный/
     velocity-стрелка или подсветка) в ограниченном rect панели; обновляется
     при тике/шаге/вводе.
3. UI: панель `Panel::Playtest` (persisted id `editor.playtest`, Panel::ALL/
   title/локализация RU-EN, default layout World или Diagnostics — выбери,
   не ломая существующий layout-тест; кнопка/индикатор режима Play в
   верхней панели/World workspace). Секции: Scene (Load/Save/Demo), Session
   (Play/Pause/Stop/Step/Reset), состояние (elapsed/steps/objects/selected),
   Save/Load state, список объектов/выбор, 2D-превью, статус/ошибки;
   скролл/клиппинг/читаемость 1024×640/1280×800, `draw_list.validate()` ok.
   Индикатор PAUSED/PLAYING заметный.
4. Тесты в playtest_ui.rs/model/app:
   - demo-сцена валидна/детерминирована; load/save `scenes/game.ogon`
     round-trip + битый/JSON/oversized/отсутствует → статус, без мутации;
   - PlaytestRunner start/pause/resume/step/tick: детерминизм (одинаковый
     старт+последовательность тиков → одинаковые OGON состояния),
     пауза не двигает, лимит шагов за кадр, ошибки dt;
   - ввод стрелок/WASD меняет движение выбранного объекта (в Play-режиме)
     и не ломает hotkeys вне Play-режима;
   - save/load state `saves/playtest.ogon` round-trip/битый/JSON/ошибка без
     project_dir → статус, restore не мутирует при ошибке, продолжение
     симуляции идентично контрольному прогону;
   - 2D-превью/UI-отрисовка/клики/скролл/1024×640/1280×800/RU-EN,
     draw_list.validate(); существующие тесты editor (~212+) зелёные.
   Проверки: `cargo test --example editor`, `cargo check --example editor`,
   `rustfmt --edition 2021` по своим файлам; полные гейты не запускать.
   Без unwrap/expect/TODO/новых allow; zero-deps; MSRV 1.70; safe Rust.
   Если общий lib временно ломается чужими WIP — проверь по фильтру ошибок и
   сообщи в отчёте; не выдумывай результаты тестов. Живой визуал проверит
   владелец.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
