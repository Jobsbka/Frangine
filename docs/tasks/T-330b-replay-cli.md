# T-330b — QA-001b: CLI replay-inspect/replay-verify + replay кодек checks

Контекст: T-330a сделал `replay.rs` (`ReplayRecording`/`Replayer`, строгий
OGON `3tone.qa.replay`, `determinism_hash`, `verify_playback`), но нет CLI
для QA-автоматизации (проверка записанных реплеев в CI). Нужно добавить
CLI-команды и тесты (zero-deps, typed-ошибки, лимиты).

## Файлы (только эти)
- `3tone/rust/src/main.rs`
- `3tone/rust/src/replay.rs` (только если нужны публичные helper’ы/тесты)
Без правок lib.rs/других rust/src (editor — T-338c2; gltf.rs — T-326f),
docs, git.

## Задача
1. `main.rs` CLI:
   - `replay-inspect <file.ogon>`: читает файл с лимитом размера (как
     другие CLI read_text/лимиты), парсит `ReplayRecording::from_ogon_str`
     (JSON/битый/лимиты → понятная RU ошибка, exit 1/2 по стилю CLI),
     печатает сводку: frames, total events/inputs, duration_seconds,
     determinism_hash (hex), window size (если есть), validation ok;
     обновить help (RU) и тесты help/dispatch.
   - `replay-verify <file.ogon>`: парсит, валидирует, проигрывает через
     `Replayer`/`verify_playback` (сверить hash/воспроизведение, число
     кадров/событий), печатает «Реплей корректен: ...» и exit 0; при
     несовпадении/битом файле/JSON → ошибка exit 1/2; тесты: валидный
     реплей, битый OGON, JSON, отсутствующий файл, неверный аргумент,
     слишком большой файл/лимит (temp-файлы в тестах создавать/удалять).
   - Возможность `--json`? не обязательно; RU-вывод основной.
2. `replay.rs` (если нужно): публичные helper’ы для сводки/проверки
   (`summary()`/`validate()` уже есть?) — минимальные аддитивные, с тестами;
   не ломать существующие 16+ тестов.
3. Проверки: `cargo test --lib replay::`, `cargo test --bins` (30+),
   `cargo test --bin threetone -- replay`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам, clippy по своим файлам; полные гейты
   не запускать. Без unwrap/expect/TODO/new allow; zero-deps; MSRV 1.70;
   safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
