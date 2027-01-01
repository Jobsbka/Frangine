# T-328a — BUILD-001a: cook проекта в 3PAK (CLI + ядро pack)

Контекст: по `docs/ROLES_CJM_GAPS.md` (T-328 P0) нет cook/упаковки проекта:
`pack.rs` умеет `PackWriter`/`PackReader` (3PAK v1/v2, blob/texture/mesh,
compression) и CLI `pack <out> [name=path]`, но не собирает проект
(`project.ogon`, `assets/`, `scenes/`, `scripts/`). Нужен production-grade
`cook` проекта в детерминированный `.3pak` с manifest и строгой
валидацией.

## Файлы (только эти)
- `3tone/rust/src/pack.rs`
- `3tone/rust/src/main.rs`
Без правок других rust/src (lib.rs не трогать), editor, docs, git.
(Другие агенты работают в `rust/src/asset_pipeline.rs`+`lib.rs` и
`examples/editor/*` — не пересекается.)

## Задача
1. `pack.rs`: добавить ядро cook (без дублирования `PackWriter`):
   - `CookLimits`/константы (макс. файлов, размер одного/всего,
     глубина обхода, имя UTF-8), `CookReport` (entries count, bytes,
     manifest name/hash, список относительных путей), typed `CookError`
     (`Display`/`Error`: I/O с путём, project.ogon отсутствует/невалиден/
     JSON отвергнут, небезопасный путь, лимиты, дубликат, pack-ошибка,
     пустой проект и т.п.);
   - `cook_project(project_dir, out_path)` (или `cook_project_to_bytes` +
     `cook_project_to_file`): проверить `project.ogon` (строго OGON,
     JSON-файл/не-OGON отвергается, `crate::ogon`/project parse без
     дублирования — переиспользовать существующий API, если он в
     библиотеке; иначе проверка структуры `#!ogon`/version/format
     проекта по образцу editor Project Manager, но не ломать API);
     детерминированно обойти `assets/`, `scenes/`, `scripts/`, `saves/`
     (если есть; `saves/` можно исключить из cook — зафиксировать решение),
     включая `project.ogon`; сортировка путей (BTreeMap), нормализация
     `/`, отказ `..`/absolute/пустых/не-UTF8/слишком длинных/симлинков
     (не следовать наружу), лимиты; каждый файл → `PackWriter::add_blob`
     с именем `assets/...`/`scenes/...`/... (или типизированно для
     известных форматов, но байты должны сохраняться точно); добавить
     `cook/manifest.ogon` (строгий OGON `format "3tone.cook.manifest"`,
     `schema "1"`: список путей, kind по расширению, size, детерминированный
     hash FNV-1a 64 или существующий хеш; версия cook; project id/name если
     извлекается); `PackWriter::build`; атомарная запись результата
     (temp-файл рядом + rename; при ошибке temp удалить, существующий
     output не портить).
   - Тесты в `pack.rs`: успешный cook временного проекта (создать temp-
     директорию с уникальным именем, cleanup), повторный cook даёт
     идентичные байты (детерминизм), `PackReader::from_bytes` читает все
     файлы и manifest, точное совпадение байтов файлов, `project.ogon`
     JSON отвергается, отсутствие project.ogon/битый OGON/пустой
     project, path escape/симлинк (если возможно на Windows пропустить
     graceful), лимиты (файл/общее число/глубина), ошибка записи не
     оставляет partial/temp, overwrite существующего выхода работает
     атомарно; без unwrap/expect/panic в библиотечном коде.
2. `main.rs`: CLI `cook <project_dir> <out.3pak>`:
   - парсинг/usage (обновить справку RU), ошибки exit 2/1 по стилю
     существующих команд (`pack`/`inspect-pack`); вызов ядра; печать
     краткого отчёта (файлов/байт/manifest) по-русски; тесты в `tests`
     (`cook` успешный на temp-проекте, ошибки: нет аргументов/нет
     project.ogon/JSON project.ogon/путь вне проекта, повторный запуск
     перезаписывает атомарно).
3. Проверки: `cargo test --lib pack::`, `cargo test --bins` (все 24+),
   `cargo check`, `rustfmt --edition 2021 src\pack.rs src\main.rs`;
   clippy по своим файлам при возможности; полные гейты не запускать.
   Zero-deps, MSRV 1.70, safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
