# T-302a — FORMAT-001a: убрать JSON из внутренних CLI-путей (free `cheapseek/iceman-contributor-free`)

Причина: решение владельца 01.01.2027 — JSON не является внутренним
форматом (0 пользователей, первый прод-релиз); OGON — единственный
внутренний формат, JSON — только явный внешний конвертер. Сейчас
`validate-graph`/`run-graph`/`validate-scene`/`inspect-scene` молча
принимают `.json` (автоопределение), что создаёт второй родной формат.

## Ограничения
- Файл (только он): `3tone/rust/src/main.rs` (CLI и CLI-тесты; без lib.rs/
  ogon_graph.rs/editor/прочих файлов/docs/git; T-304b2 правит ga_backend,
  T-289 — examples/editor).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. `validate-graph` и `run-graph` принимают **только OGON** (`.ogon` /
   заголовок `#!ogon`); `.json`/JSON-содержимое → понятная русская ошибка
   (exit 2) с подсказкой «используйте convert-graph для явной конвертации».
2. `validate-scene` и `inspect-scene` принимают **только OGON** (`.ogon`
   / native OGON; сохранить `--json` как формат отчёта, если он есть —
   это вывод, не входной формат); `.json`/JSON-содержимое → понятная
   ошибка (exit 2) с подсказкой «используйте convert-scene».
3. Явные внешние конвертеры **оставить**: `convert-graph <json|ogon>
   <ogon|json>`, `convert-scene <json|ogon> <ogon|json>` — единственный
   путь для JSON-импорта/экспорта (внешний обмен). `inspect-ogon` уже
   только `.ogon`.
4. Обновить `--help` (явно указать: JSON — только через convert-*).
5. Обновить CLI-тесты в `main.rs`: существующие тесты, использовавшие
   JSON для validate/run/inspect/validate-scene → перевести на OGON
   (создавать OGON-файл через `convert-*`/OGON API или писать `#!ogon`);
   добавить тесты: JSON в validate-graph/run-graph/validate-scene/
   inspect-scene → exit 2 и понятное сообщение; convert-* по-прежнему
   конвертирует JSON↔OGON; `.ogon`-путь работает; детерминизм; без
   временных файлов в репо (только `%TEMP%` с очисткой).
6. Проверки: `cargo test --bins`, `cargo check`, `cargo clippy
   --all-targets -- -D warnings` (0 ошибок в main.rs; внешние игнорируй/
   сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `cargo doc --no-deps`, rustfmt `rust/src/main.rs`. Отчёт по Agents.md;
   без мусора/отчётов в repo.
