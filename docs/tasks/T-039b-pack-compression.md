# T-039b — `3PAK` v2: сжатие записей `3LZ1`, обратная совместимость с v1

Статус: todo (готово к передаче субагенту 30.12.2026 13:26). P2.
Основание: T-039a (`compress.rs` — `3LZ1` v1 готов), T-012 (`pack.rs` —
`3PAK` v1: `PackWriter`/`PackReader`/`PackKind`/`PackError`, CRC-32,
сортировка имён, лимиты), T-034b (`AssetManager` уже читает `PackReader`).
Зависит от T-039a/T-012/T-034b (в main).

## Цель
Интегрировать `compress::compress`/`decompress` в формат `3PAK`: **версия 2**
с флагом сжатия на запись, CRC-32 по несжатому payload, обратная
совместимость чтения v1; writer автоматически сжимает запись, только если
`3LZ1` меньше исходных данных (иначе хранит как есть). Без сторонних
зависимостей, с защитой от decompression bomb/битых входов.

## Объём (файлы: `3tone/rust/src/pack.rs`, при необходимости минимально
`3tone/rust/src/assets.rs` для маппинга ошибок; другие не трогать)
1. **Формат (задокументируй в module docs)**:
   - v1 (чтение, без изменений): magic `3PAK`, version u32=1, count u32,
     entries: name_len u16, kind u8, flags u8 (в v1 должен быть 0? — текущий
     writer пишет 0; reader v1 может игнорировать/требовать 0 — сохрани
     текущее поведение), crc32 u32, size u64, name, data.
   - v2 (запись; чтение): magic `3PAK`, version u32=2, count u32; entries:
     name_len u16, kind u8, flags u8 (bit0 = payload сжат `3LZ1`; остальные
     биты обязаны быть 0 -> иначе InvalidFormat), crc32 u32 (CRC-32
     **несжатого** payload), uncompressed_size u64, stored_size u64, name,
     stored_data (stored_size байт; если flags bit0 — `3LZ1` поток,
     распаковывается в ровно uncompressed_size байт, иначе stored_data ==
     payload и stored_size == uncompressed_size).
   - `PackWriter::new()` (или default) пишет **v2**; `build()` для каждой
     записи: `compress::compress(data)`; если Ok(c) и `c.len() < data.len()`
     -> flags=1, stored=c; иначе flags=0, stored=data (ошибка compress,
     например вход >64 MiB, не роняет writer — fallback без сжатия,
     задокументируй); CRC-32 считается по `data` (несжатому); total size
     (заголовок+записи с stored_size) проверяется по MAX_PACK_BYTES;
     сортировка по имени и детерминизм сохраняются.
   - `PackReader::from_bytes`: поддержать версии 1 и 2 (version != 1 && != 2
     -> UnsupportedVersion); для v2:
     * проверить flags (только 0/1), размеры/границы (checked-арифметика,
       stored_data в пределах bytes, uncompressed_size <= MAX_PACK_BYTES,
       общий суммарный uncompressed_size всех записей <= MAX_PACK_BYTES
       (защита от zip-bomb; иначе SizeLimit/InvalidFormat — выбери и
       задокументируй), `stored_size <= MAX_PACK_BYTES`);
     * если compressed: `compress::decompress(stored, uncompressed_size as
       usize)` (ошибки -> `PackError::Compression(CompressError)`),
       проверить длину == uncompressed_size; затем CRC-32 по распакованному
       payload -> ChecksumMismatch при несовпадении; если uncompressed:
       проверить stored_size == uncompressed_size и CRC;
     * PackReader хранит распакованный payload (как v1) -> `read_blob`/
       `read_texture`/`read_mesh`/`size` (возвращает несжатый размер)/
       `kind`/`names` работают без изменений; `PackError::Compression(
       CompressError)` (+Display/From/source) добавить; `PackError::Asset`
       остаётся boxed из T-034b.
2. **Тесты** (`pack.rs`; существующие v1/roundtrip/CLI тесты не ломать;
   если существующие тесты проверяют version/байты writer'а — поправь
   ожидания на v2 осознанно, сохранив проверку v1 reader отдельным тестом):
   - PackWriter v2: запись с повторяющимся blob (например 10k одинаковых
     байт) -> flags bit0=1, stored_size < uncompressed_size, заголовок
     version=2; несжимаемые/короткие данные -> flags=0, stored_size ==
     uncompressed_size; texture/mesh/blob roundtrip через PackReader
     (данные/нормали/UV совпадают), `size()` = несжатый размер, сортировка
     имён/детерминизм байт-в-байт;
   - v1 reader: вручную собрать/оставить v1-байты (helper в тесте: magic,
     version=1, count, entry с flags=0, crc, size, name, data) ->
     PackReader читает blob/texture/mesh, size/kind/names;
   - ошибки v2: version=3 -> UnsupportedVersion; flags с битами >1 ->
     InvalidFormat; битый `3LZ1` поток -> PackError::Compression(...);
     неверный uncompressed_size/длина распаковки, CRC mismatch (подменить
     байт в сжатом/несжатом payload -> ChecksumMismatch/Compression);
     усечённые заголовок/имя/stored_data; stored_size/uncompressed_size
     переполнение/выход за границы; zip-bomb: суммарный uncompressed_size
     > лимита (заголовки/маленькие данные, без реальной гигантской
     аллокации; декодер не должен аллоцировать больше лимита) -> ошибка;
     все ошибки через Result без паник;
   - `PackError: Display + Error + source` (для Compression/Io/Asset),
     `From<CompressError>`; `cargo test --lib` (все, включая assets/CLI
     pack-тесты) зелёные; `cargo clippy --lib --tests -- -D warnings` — 0
     ошибок; `cargo run -- pack/inspect-pack/unpack` локально? — если
     просто, проверь CLI pack/inspect/unpack на temp-файле (не обязательно,
     но CLI-тесты в `main.rs` должны пройти).
3. **Оформление**: doc-комментарии на английском; спецификация v2/флагов/
   CRC/лимитов/fallback/zip-bomb политики — в module docs. Файлы только
   `pack.rs` (+ минимально `assets.rs` при необходимости); не трогай docs/
   CHANGELOG/README/compress.rs. MSRV 1.70, zero-deps, без `unsafe`/`#[allow]`/
   `unwrap()`/`expect()`/`panic!` в библиотечном коде. Локально: rustfmt,
   `cargo test --lib pack::`, `cargo test --lib assets::`, `cargo test --lib`,
   `cargo check`, `cargo clippy --lib --tests -- -D warnings`. Полные гейты
   не запускай. Отчёт по Agents.md с временем, форматом/лимитами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `pack.rs`/
  `assets.rs`.
- v2 без реального сжатия/распаковки, отсутствие проверки CRC/флагов/размеров/
  границ/zip-bomb, падение на битом `3LZ1` или усечённом паке, потеря
  обратной совместимости v1 (или поломка `AssetManager`/CLI pack-тестов),
  недетерминированный вывод writer'а.
- Тесты только на happy path; нет проверок v1/v2, corrupted/CRC/bomb/лимитов.

## Не-цели
- Изменение формата `3LZ1`/кодека (T-039a); сжатие заголовков/имён; другие
  алгоритмы (Huffman/range coder); потоковая распаковка; CLI-флаги сжатия.
