# T-299a — LIMITS-TEXT: поднять лимиты диалогов и DSL (free `opencode/iceman-free`)

Причина: `docs/LIMITS_AUDIT.md` §6: для сценариста/Developer IDE текущие
лимиты `dialogue.rs`/`dsl.rs` тесные (1024 узла, 16 выборов, 32 строки,
2048 символов; DSL 64KB/8192 токенов/1024 стейтмента/64 идентификатор).

## Ограничения
- Файлы (только они): `3tone/rust/src/dialogue.rs`,
  `3tone/rust/src/dsl.rs` (и только тесты/константы; без lib.rs/main.rs/
  ui_dialogue.rs/других файлов, docs, git).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. Поднять `dialogue.rs` (с сохранением всех проверок и typed ошибок):
   - `MAX_DIALOGUE_NODES`: 1024 → 16_384;
   - `MAX_DIALOGUE_CHOICES`: 16 → 64;
   - `MAX_DIALOGUE_LINES`: 32 → 128;
   - `MAX_DIALOGUE_TEXT_CHARS`: 2048 → 8192;
   - `MAX_DIALOGUE_CONDITION_DEPTH`: 16 → 64;
   - `MAX_DIALOGUE_EFFECTS`: 32 → 128;
   - `MAX_DIALOGUE_VARIABLES`/`FLAGS`/`ITEMS`: 1024 → 16_384;
   - `MAX_DIALOGUE_NAME_CHARS`: 128 → 256.
2. Поднять `dsl.rs`:
   - `MAX_DSL_SOURCE_BYTES`: 64 KiB → 1 MiB;
   - `MAX_DSL_TOKENS`: 8192 → 65_536;
   - `MAX_DSL_STATEMENTS`: 1024 → 16_384;
   - `MAX_DSL_IDENTIFIER_CHARS`: 64 → 128;
   - `MAX_DSL_STRING_BYTES`: 4 KiB → 16 KiB (или 64 KiB, если тесты/парсер
     ок);
   - `MAX_DSL_DEPTH`: 64 → 128;
   - `MAX_DSL_ALIASES`: 256 → 1024.
   Не допускать рекурсии без глубинного лимита/переполнений; проверять
   stack safety (итеративные парсеры/явные лимиты сохранить).
3. Обновить тесты, которые ожидают старые границы (используйте
   минимальные данные, не строки по 16k реальных узлов, где достаточно
   проверить граничные значения/валидацию; для `MAX_DIALOGUE_NODES`/DSL
   source/tokens можно проверить ровно лимит/лимит+1 без гигантских
   аллокаций там, где разумно). Добавить тесты новых границ, отказа на
   limit+1 с правильным limit в ошибке, round-trip JSON диалога с
   расширенными текстами/выборами, DSL parse/execute на источнике >64KB
   (или на границе), детерминизм, benchmark-smoke без `Instant`.
4. Проверки: `cargo test --lib dialogue::`, `dsl::`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние игнорируй/сообщи; параллельно T-293 правит collab.rs/
   location_ops.rs), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без
   мусора/отчётов в repo.
