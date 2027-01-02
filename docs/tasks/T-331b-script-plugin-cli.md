# T-331b — SCRIPT-001b: CLI plugin-inspect/script-run для script/plugin runtime

Контекст: T-331a сделал `plugin.rs` OGON Manifest (`3tone.plugin.manifest`)
и `script_runtime.rs` (`ScriptRuntime`/`ScriptPlugin`/OGON bundle
`3tone.plugin.bundle`, sandbox DSL handlers). Нужны CLI-команды для
inspect/run (QA/инструменты/CI) с лимитами и понятными RU-ошибками.

## Файлы (только эти)
- `3tone/rust/src/main.rs`
- `3tone/rust/src/plugin.rs` / `3tone/rust/src/script_runtime.rs` (только
  если нужны публичные helper’ы для CLI; не ломать API/тесты)
Без правок lib.rs/других rust/src (editor — T-338c4; gltf.rs — T-326g;
ai.rs — T-324e; physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4;
PBR — T-323e), docs, git.

## Задача
1. `main.rs` CLI:
   - `plugin-inspect <manifest.ogon>`: читает файл с лимитом размера,
     парсит `PluginManifest::from_ogon_str` (JSON/битый/неверный формат →
     RU ошибка exit 2), печатает сводку: name/version/description/
     dependencies count/extension points/capabilities; help обновить.
   - `script-run <bundle.ogon> [<handler-or-script-name>] [--timeout-ms N?]
     [--max-steps N?]`: читает/парсит `ScriptRuntime`/`ScriptPlugin` OGON
     bundle (`3tone.plugin.bundle` — проверить API T-331a), валидирует;
     если имя не указано — первый скрипт/extension point (детерминированно)
     или список доступных + ошибка?; запускает с дефолтными лимитами
     (ScriptLimits) / опциональными флагами в пределах максимумов;
     печатает outcome (plugin/script/steps/outputs/JSON) или понятную RU
     ошибку (PermissionDenied/LimitExceeded/Parse/InvalidManifest и т.п.)
     с exit 2; без паник/unwrap; лимиты размера файла/времени.
   - Тесты в main.rs: help содержит команды; валидный manifest inspect;
     валидный bundle script-run (простой DSL-скрипт, построить OGON bundle
     через публичный API script_runtime/plugin в тесте), ошибки: JSON/
     битый OGON/лимит размера/неизвестный скрипт/лимит шагов/отсутствующий
     файл/неверные аргументы; temp-файлы создавать/удалять.
2. При необходимости добавить в script_runtime.rs небольшие публичные
   helper’ы (summary/available names/first script) с тестами; существующие
   11+ тестов script_runtime и 14 plugin зелёные.
3. Проверки: `cargo test --lib script_runtime::`, `cargo test --lib
   plugin::`, `cargo test --bins` (34+), `cargo test --bin threetone --
   plugin`, `cargo check`, `rustfmt --edition 2021` по своим файлам, clippy
   по своим файлам; полные гейты не запускать. Zero-deps, MSRV 1.70, safe
   Rust, без unwrap/expect/TODO/новых allow в production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
