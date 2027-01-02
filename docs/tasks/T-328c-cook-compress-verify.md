# T-328c — BUILD-001c: cook compression + verify-pack (3PAK)

Контекст: T-328a сделал `cook_project` (детерминированный 3PAK с
`cook/manifest.ogon`, `PackKind::Blob`, лимиты/атомарная запись) и CLI
`cook <project_dir> <out.3pak>`; `pack.rs` умеет `PackCompression`/3LZ1 для
entries, `inspect-pack`/`unpack` есть. Нужно добавить cook-компрессию и
команду верификации целостности архива (release/CI).

## Файлы (только эти)
- `3tone/rust/src/pack.rs`
- `3tone/rust/src/main.rs`
Без правок lib.rs/других rust/src (editor — T-338c4; gltf.rs — T-326g;
ai.rs — T-324e; physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4;
render/shader/platform_gl/headless/material — T-323e; audio_nodes/dsp —
T-320e; replay.rs — T-330d; locale.rs — T-327c; midi.rs — T-320f), docs,
git.

## Задача
1. `pack.rs`:
   - Аддитивно: `CookCompression` (`None`, `Auto` — сжимать только
     выигрышные/сжимаемые файлы 3LZ1, `Force` — всегда LZ) и
     `CookOptions`/`cook_project_with_options(project_dir, out_path,
     &CookOptions)` (или `cook_project_to_bytes_with_options`); существующий
     `cook_project` сохраняет текущее поведение (None/без сжатия) и байты
     детерминированно; для каждого файла использовать
     `PackWriter::add_blob_with_compression(..., PackCompression::...)`
     (проверить API PackCompression/3LZ1: Auto выбирает сжатие если
     результат меньше исходника, иначе None; Force — LZ); manifest
     `cook/manifest.ogon` отражает compression flag/сжатый размер/исходный
     размер/hash (по возможности; сверить формат/совместимость T-328a —
     аддитивно поле/или текущие поля; существующие manifest-тесты не
     ломать); лимиты/ошибки/детерминизм (повторные байты идентичны;
     распакованные байты точно равны исходным).
   - `verify_pack(path/bytes) -> Result<PackVerifyReport, PackError/CookError>`
     (или `verify_pack_file`): читает архив через `PackReader`, проверяет
     заголовок/CRC/размеры (reader уже валидирует?), наличие
     `project.ogon`/`cook/manifest.ogon`, парсит manifest, сверяет список
     entries/размеры/hash/сжатие с фактическими данными (распаковывая),
     проверяет `project.ogon` OGON; typed `VerifyError`/отчёт
     (entries_checked/bytes/manifest ok/hash mismatches/missing/extra);
     лимиты; ошибки без паники; zero-deps/MSRV 1.70/safe Rust.
   - Тесты: cook None/Auto/Force (байты/распаковка/детерминизм/сжатие
     действительно уменьшает на сжимаемом файле), verify success на
     cooked архиве; повреждение байта/CRC/удаление entry/подмена manifest/
     лишний entry/JSON-проект/невалидный pack → typed ошибка/отчёт; лимиты;
     существующие pack 16+ тестов зелёные.
2. `main.rs` CLI:
   - `cook <project_dir> <out.3pak> [--compress auto|none|force]` (парсинг/
     валидация/help RU/ошибки; без флага поведение T-328a); вывод сводки
     (файлы/байты/сжатых).
   - `verify-pack <file.3pak>`: запускает verify_pack, печатает «Архив
     корректен: ...» + exit 0, при ошибках — понятная RU ошибка exit 2;
     help/тесты (ход валидный, повреждённый, отсутствующий файл, лишние
     аргументы, --compress неверный, temp-файлы чистятся).
3. Проверки: `cargo test --lib pack::`, `cargo test --bins` (38+),
   `cargo test --bin threetone -- cook/verify`, `cargo check`, `rustfmt
   --edition 2021 src\pack.rs src\main.rs`, clippy по своим файлам;
   полные гейты не запускать. Без unwrap/expect/TODO/new allow; zero-deps;
   MSRV 1.70; safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
