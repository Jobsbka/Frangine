# T-331a — SCRIPT-001a: Script/plugin runtime (OGON manifest + sandboxed handlers)

Контекст: `plugin.rs` (манифесты/зависимости/extension points/handler
registry/load order, JSON-only) и `dsl.rs`/`execution.rs` (DSL/песочница)
есть, но нет исполняемого script/plugin-рантайма и OGON-кодека манифестов
(T-331 P1). Нужен аддитивный production-слой (zero-deps, лимиты, typed-
ошибки, детерминизм, OGON-first).

## Файлы (только эти)
- `3tone/rust/src/plugin.rs` (аддитивно OGON-кодек манифеста/реестра, если
  нужно)
- `3tone/rust/src/script_runtime.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod script_runtime;`)
Без правок других rust/src (editor — T-332b; ai.rs — T-324d), docs, git.

## Задача
1. Изучить `plugin.rs` (`PluginManifest`/`PluginRegistry`/handlers),
   `dsl.rs` (Dsl parse/run/Statements), `execution.rs` (sandbox/бюджеты/
   лимиты) и `ogon.rs`.
2. `plugin.rs`: нативный OGON-кодек `PluginManifest`:
   `to_ogon_string`/`from_ogon_str` (строгий `OgonDocument`, format
   `"3tone.plugin.manifest"`, schema 1, name/version/description/
   dependencies/extension_points/капабилити, canonical, JSON reject,
   round-trip, лимиты/typed-ошибки); при необходимости registry
   serialize/deserialize OGON (или в script_runtime).
3. `script_runtime.rs`:
   - Типы: `ScriptId`/`ScriptEntry { name, source/script, entry_point?,
     max_steps?, capabilities? }`, `ScriptPlugin { manifest:
     PluginManifest, scripts: BTreeMap<String, ScriptEntry> }`,
     `ScriptRuntime` с `PluginRegistry`/`ScriptPlugin` регистрацией,
     `invoke(plugin, handler, args?)`/`run_script(name, input?)` с
     детерминированной песочницей: лимиты шагов/времени/памяти/вывода/
     размера скрипта (использовать `dsl.rs`/`execution.rs` ограничения или
     добавить собственные счётчики без дублирования опасного кода),
     typed `ScriptRuntimeError` (`Display`/`Error`: UnknownPlugin/Handler/
     Script, InvalidManifest, Parse, LimitExceeded, Execution, Io/no
     permissions, UnsupportedOp...); без panic/overflow/недетерминизма.
   - Возможность выполнять DSL-скрипты как обработчики extension points:
     зарегистрировать handler в `PluginRegistry` (или собственный registry)
     который исполняет `ScriptEntry` с sandbox-бюджетом и возвращает
     типизированный `ScriptOutcome`/ошибку; `invoke_handlers` существующий
     не ломать. Если DSL не поддерживает входные параметры/возврат — явно
     задокументируй контракт (например script → результат/лог/переменные
     в ограниченном контексте; минимум: безопасное исполнение с лимитами +
     typed результат).
   - OGON save/load `ScriptPlugin`/реестра (`3tone.plugin.bundle` или
     manifest+scripts), strict round-trip/JSON reject/limits/errors;
     детерминированный порядок.
   - Тесты: manifest OGON round-trip/JSON reject/все ошибки/limits;
     script_runtime register/invoke успешный DSL-скрипт (простой
     арифметический/графовый), ограничение шагов/лимиты → typed ошибка,
     неизвестный плагин/обработчик/скрипт, невалидный/пустой скрипт,
     изоляция ошибок (один handler падает — registry consistency),
     детерминизм повторного запуска, load order зависимостей, bundle OGON
     round-trip, без unwrap/expect/panic/TODO/новых allow; zero-deps;
     MSRV 1.70; safe Rust.
4. Проверки: `cargo test --lib script_runtime::`, `cargo test --lib
   plugin::`, `cargo test --lib dsl::`, `cargo test --lib execution::`,
   `cargo check`, `rustfmt --edition 2021` по своим файлам, clippy по своим
   файлам; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
