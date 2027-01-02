# T-330e — QA-001e: CLI `replay-diff` (сравнение двух записей) в main.rs

Контекст: CJM-скоркарта: QA/плейтест — есть CLI `replay-inspect`/
`replay-verify` (T-330b), API `ReplayRecording::diff`/`diff_exact`/
`diff_with_tolerance`/`verify_equivalent`/`summary_string`/`subrange`
(T-330d), но нет CLI сравнения двух реплеев для CI/регрессий. Нужна
production-команда в `main.rs` (zero-deps, лимиты, RU-ошибки, тесты).

## Файлы (только этот)
- `3tone/rust/src/main.rs`
Без правок lib.rs/других rust/src (particles.rs — T-333a; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; midi.rs — T-320h;
navgrid.rs — T-324g; examples/editor/* — T-321b), docs, git.

## Задача
1. Изучить `main.rs` (run/help, существующие `replay-inspect`/`replay-verify`,
   `read_replay_source`/`load_replay_recording`/`format_replay_error`,
   тесты CLI) и `replay.rs` (diff API, ReplayDiff/ReplayFrameDiff/
   ReplayFrameDiffKind/ReplayDiffSide, summary_string, tolerance).
2. Добавить команду:
   - `replay-diff <a.ogon> <b.ogon> [--tolerance] [--dt-eps N]
     [--coord-eps N]` (или `--tolerance <dt_eps> <coord_eps>` — выбери
     простой явный синтаксис, задокументируй в help; проверка аргументов,
     неизвестные флаги/лишние аргументы/NaN/Inf/отрицательные/слишком
     большие eps → понятная RU-ошибка, exit 2).
     Читает оба файла через существующий лимит `MAX_REPLAY_SOURCE_BYTES`,
     парсит `ReplayRecording::from_ogon_str` (JSON/битый/лимит → RU-ошибка
     через format_replay_error с путём), вызывает `diff_exact` или
     `diff_with_tolerance` (при --tolerance), печатает детерминированный
     отчёт: пути/хэши/число кадров/длительности, identical/divergence_count,
     first_divergence (frame_index/kind/field/side/left/right) + bounded
     details + summary_string; exit 0 если identical, **exit 1 если есть
     расхождения** (CI-семантика — задокументируй в help/выводе), exit 2
     при ошибках (IO/парсинг/аргументы/лимиты).
   - Опционально `--summary-only`/`--quiet` (краткий вывод) если просто.
3. help (RU) обновить, добавить тесты main.rs: identical → exit 0 +
   отчёт; различающиеся (dt/inputs/длина) → exit 1 + кадр/поле/расхождение;
   tolerance: в пределах eps → identical/exit 0, вне → exit 1; битый/
   JSON/oversized/отсутствующий файл → exit 2 + RU-ошибка; неверные
   аргументы/флаги/eps (NaN/Inf/отрицательный)/один файл → exit 2;
   детерминизм вывода; temp-файлы чистятся; существующие тесты bins (42+)
   зелёные. Без unwrap/expect/TODO/новых allow в production-коде;
   zero-deps; MSRV 1.70; safe Rust.
4. Проверки: `cargo test --bin threetone -- replay`, `cargo test --bins`,
   `cargo check`, `rustfmt --edition 2021 src\main.rs`, clippy по main.rs;
   полные гейты не запускать. Если общий crate временно ломается чужими
   WIP — проверь изолированно/сообщи.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
