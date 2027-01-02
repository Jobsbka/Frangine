# T-332b — STORY-004b: Play/Preview сценарного рантайма в Story workspace

Контекст: T-332a сделал `scenario_runtime.rs` (`StoryRuntime`, сцены/цели/
переменные/события/диалоги через `DialogueSession`, OGON state); Story
workspace (T-294c) только редактирует `ScenarioDocument`. Нужно добавить
preview/play-режим сценария в Story-панели редактора.

## Файлы (только editor)
- `3tone/examples/editor/story.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/lang.rs`
Без правок `rust/src/**` (другие агенты: `plugin.rs`/`script_runtime.rs`+
lib.rs — T-331a; `ai.rs` — T-324d), docs, git.

## Задача
1. В Story-состоянии/`story.rs`:
   - `StoryPreviewPlayState`/аналог: `runtime: Option<StoryRuntime>`,
     `active: bool`, выбранная цель/диалог, статус/ошибка, лог последних
     событий; `start_preview_runtime` (построить `ScenarioDocument` из
     текущего редактора/валидировать, `StoryRuntime::new(...)`, ошибки в
     статус без паники), `reset/stop`, `advance_scene` (доступные
     next_scenes/выбор), `complete_objective`/`set_objective_status`,
     `set_variable` (типизированно: bool/int/float/string по scenario.rs),
     `start_dialogue`/`dialogue_view`/`advance_page`/`choose(index)` —
     эффекты диалога применяются к переменным/целям/сценам через
     `StoryRuntime`; ошибки (диалог активен/цель не найдена/неверный тип/
     лимит) в статус/лог без частичных мутаций.
   - Просмотр состояния: текущая глава/сцена/цель, список целей со
     статусами, переменные, активный диалог (speaker/text/choices/available),
     журнал событий (bounded).
   - Опционально save/load runtime state OGON (`3tone.story.runtime_state`)
     в temp/проект (`saves/story_preview.ogon`) — если просто, иначе
     задокументировать только in-memory preview.
2. UI Story-панели: секция «Предпросмотр / Play»: Start/Stop/Advance/Complete
   objective/диалог/выбор; просмотр состояния и лога; кнопки/клики,
   скролл/клиппинг, RU/EN строки (RU основная), шрифты/читаемость как
   Story/DCC, 1024×640 и 1280×800 без нулевых/перекрытий; существующее
   редактирование/CRUD/Validate/OGON save/load не ломать.
3. Тесты в `story.rs`/model/app: мини-сценарий в редакторе → Start →
   Advance/Complete objective/переменные/диалог с выбором → эффекты видны в
   состоянии; ошибки (невалидный сценарий/неверный выбор/активный диалог) не
   паникуют/не мутируют; UI-отрисовка/клики/1024×640/1280×800/RU-EN;
   `cargo test --example editor` все зелёные (~199+).
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO/new allow; zero-deps; MSRV 1.70; safe Rust. Живой
   визуал проверит владелец.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
