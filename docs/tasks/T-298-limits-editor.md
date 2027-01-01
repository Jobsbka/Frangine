# T-298 — LIMITS-EDITOR: лимиты редактора (free `cheapseek/beam-contributor`)

Причина: `docs/LIMITS_AUDIT.md` §3: `MAX_PROJECT_NODES=512`,
`MAX_PROJECT_LINKS=2048`, `MAX_CONTENT_SCAN_ENTRIES=512`,
`MAX_GLOBAL_SEARCH_RESULTS=10`, `MAX_HISTORY_ENTRIES=128`,
`MAX_RECENT_PROJECTS=8`, а `examples/editor/location_scene.rs` держит
`MAX_LOCATION_PARTICLES=2048` при движковом 1024.

## Ограничения
- Файлы (только они): `3tone/examples/editor/model.rs`,
  `3tone/examples/editor/command_history.rs`,
  `3tone/examples/editor/location_scene.rs` (без app/lang/main/rust/src/
  docs/git; T-288 (paid) начнётся после этой задачи и будет править
  editor/model.rs/app.rs — поэтому не затягивать).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. `model.rs`:
   - `MAX_PROJECT_NODES` 512 → **16_384**;
   - `MAX_PROJECT_LINKS` 2048 → **65_536**;
   - `MAX_GLOBAL_SEARCH_RESULTS` 10 → **256** (если UI-палитра не умеет
     прокрутку — проверить, что список не ломает вёрстку/клиппинг на
     1280×800/1024×640; при необходимости ограничить отображение
     прокруткой/страницей, но модель и поиск не должны терять результаты
     после 10);
   - `MAX_CONTENT_SCAN_ENTRIES` 512 → **8192** (без бесконечного скана;
     лимит остаётся safety-потолком);
   - `MAX_RECENT_PROJECTS` 8 → **32**; `MAX_RECENT_FILE_BYTES` 256 KiB →
     1 MiB (если разумно).
   Проверить, что парсинг/валидация OGON-проекта принимает новые значения
   nodes/links и не ломает старые проекты; тесты на большие графы
   (генерация без гигантских строк/памяти), лимит+1 → понятная ошибка.
2. `command_history.rs`:
   - `MAX_HISTORY_ENTRIES` 128 → **512** (учитывать память снимков
     EditorEdit; если полный снапшот сцены ~100 КБ, 512 может быть
     ~50 МБ — проверь/задокументируй; при риске выбрать 256–512 и
     обосновать в отчёте; не допускать OOM);
   - `MAX_BATCH_DEPTH` 32 → **64**; `MAX_BATCH_OPERATIONS` 1024 → **4096**;
     `MAX_LABEL_CHARS` 128 → 256 (если нужно).
   Тесты: undo/redo на глубине >128 (или новой границе), лимит+1,
   batch-операции, откат при ошибке, детерминизм, benchmark-smoke без
   `Instant`.
3. `location_scene.rs`:
   - `MAX_LOCATION_PARTICLES` заменить на движковую константу
     `threetone::environment_kit::MAX_NATIVE_PARTICLES` (сейчас 1024)
     либо синхронизировать значение; убрать расхождение 2048 vs 1024,
     обновить тесты/ошибки.
4. Проверки: `cargo test --example editor` (132+ passed; учти, что T-288
   может ещё не начаться — ты работаешь первым), `cargo test --lib
   command_history::` (если модуль отдельный — проверь, где тесты),
   `cargo check`, `cargo clippy --all-targets -- -D warnings` (0 ошибок в
   ваших файлах; внешние игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt по своим
   файлам. Отчёт по Agents.md; без мусора/отчётов в repo.
