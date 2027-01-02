# T-332a — STORY-004a: Scenario runtime (state/objectives/dialogue/Save OGON)

Контекст: есть `scenario.rs` (ScenarioDocument: главы/сцены/цели/переменные/
диалоги, OGON), `dialogue.rs` (DialogueSession/условия/эффекты/состояния),
Story workspace (редактор). Нет игрового рантайма сценария: нельзя
пройти сценарий/квесты/диалоги с сохранением состояния. Нужен production
runtime-core в новом модуле (zero-deps, детерминизм, лимиты, typed-ошибки).

## Файлы (только эти)
- `3tone/rust/src/scenario_runtime.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod scenario_runtime;`)
Без правок других rust/src (`ai.rs` — T-324c; editor — T-290b), docs, git.

## Задача
1. Внимательно изучить `scenario.rs` и `dialogue.rs` (типы глав/сцен/целей/
   переменных/диалогов, условия/эффекты, DialogueSession, OGON):
   - `ScenarioRuntime`/`StoryRuntime`: создаётся из `&ScenarioDocument` +
     начального состояния (chapter/scene/objective, variables значения
     Bool/Int/Float/String? — по фактическим типам scenario.rs); ошибки
     валидации (нет стартовой сцены/дубликаты/неизвестные ссылки/NaN/лимиты)
     → typed `ScenarioRuntimeError` (`Display`/`Error`).
   - Прогресс: `start`, `current_scene/objective/dialogue`, `advance_scene`/
     `complete_objective(id)`/`set_objective_status`, `set_variable`/
     `get_variable` (типизированно/с проверками), события/действия
     (`apply_event(name)`? если supported), условия выполнения
     (`evaluate_condition`/`scene_available`/`objective_available`),
     переходы `next_scenes`/ветвления, детерминированный порядок,
     транзакционность ошибок (невалидное действие не мутирует состояние).
   - Диалоги: старт диалога по id/из сцены, `dialogue_view`/`choose(index)`/
     `advance_page`, применение эффектов/условий из `dialogue.rs` к
     переменным/целям/сценам (через существующий `DialogueSession` не
     дублировать), завершение диалога, журнал событий/лога (bounded).
   - Сохранение/загрузка состояния: строгий OGON (`OgonDocument`, format
     `"3tone.story.runtime_state"`, schema 1, canonical/детерминизм):
     текущие глава/сцена/цели/переменные/состояние диалога (если активен)/
     журнал; round-trip продолжает сценарий ровно с того же места; JSON
     reject; отказы на неизвестные/битые поля/типы/ссылки/NaN/лимиты;
     атомарная запись `to_ogon_string/from_ogon_str` (+ helper save/load
     файла? опционально).
   - Лимиты/безопасность: лимиты переменных/целей/сцен/активных диалогов/
     лога/размера строк; NaN/Inf; целочисленные переполнения; без
     unwrap/expect/panic/TODO/новых allow; zero-deps; MSRV 1.70; safe Rust.
2. Тесты: пройти мини-сценарий (глава→сцена→цели→диалог с выбором и
   эффектами→следующая сцена/конец), условия/переменные разных типов,
   невалидные действия/отсутствующие id/незавершённый диалог/лимиты не
   мутируют состояние, save/load OGON round-trip (в середине сценария и
   в середине диалога) + JSON/битые данные reject, детерминизм повторного
   прохождения, load в другой документ/несовместимый сценарий → typed
   ошибка; использовать существующие хелперы scenario/dialogue для
   построения тестовых документов (или OGON/структуры). 
3. Проверки: `cargo test --lib scenario_runtime::`, `cargo test --lib
   scenario::`, `cargo test --lib dialogue::`, `cargo check`, `rustfmt
   --edition 2021 src\scenario_runtime.rs src\lib.rs`, clippy по своим
   файлам; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
