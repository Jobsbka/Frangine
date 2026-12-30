# T-039a — Собственный lossless LZ-кодек (блэк-бокс `compress`/`decompress`)

Статус: done (T-039a принят 30.12.2026 после ревью; полные гейты — в конце
смены). Получено: 2026-12-30 13:20 GMT+3. Возвращено: 2026-12-30 13:23
GMT+3. Длительность (факт): 3 мин.

## Результат приёмки (T-039a)
- `compress.rs`: формат `3LZ1` v1 (little-endian): заголовок 13 байт
  (magic `3LZ1`, version u8=1, uncompressed_len u64 LE), поток токенов
  (token: literal_len в старшем ниббле/extra bytes при 15, литералы, затем
  match_len-4 в младшем ниббле/extra bytes и offset u16 LE; offset !=0 &&
  <= out.len(); overlap copy; поток завершается при достижении
  uncompressed_len; финальный литеральный токен с младшим нибблом 0 при
  необходимости; точное совпадение длины и исчерпание входа).
- `compress`: greedy LZ77 (hash-таблица 16384 записей по 4-байтовым
  последовательностям, MIN_MATCH=4, MAX_MATCH=65535, MAX_OFFSET=65535,
  MAX_INPUT_BYTES=64 MiB, MAX_DECOMPRESSED_BYTES=64 MiB, MAX_COMPRESSED_BYTES=
  MAX_INPUT + MAX_INPUT/255 + 1024), `try_reserve_exact`, checked-арифметика,
  детерминизм; `decompress(input, max_output)`: проверка magic/version/
  declared_len <= max_output и MAX_DECOMPRESSED до аллокации, все границы
  токенов/литералов/offset/extra-bytes/overflow, `TrailingBytes`/
  `LengthMismatch`; `CompressError` (Clone/Debug/Eq/PartialEq, Display+Error)
  со всеми ошибками.
- 11 тестов `compress::` (wire-format `aaaaaaaaaa`/`abcd`, roundtrip пустых/
  коротких/256 значений/текста/повторов/паттернов/LCG 100/300 KiB/смешанных
  200 KiB, детерминизм, сжатие повторов < 1/4, границы extra-length, max_output
  ==/len-1/0, огромный declared len -> OutputLimitExceeded без аллокации,
  битые magic/version/усечения/токены/литералы/offset/extra, offset=0/>len,
  match/literals за пределы, trailing bytes, 4096 0xFF extra, overlap offset
  1/2, match в конце без финального токена, 600 мутаций + 800 случайных
  потоков без паник, Display/Error/source/Clone/Eq); `cargo test --lib` — 630
  passed; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
- Риски/замечания: `InputLimitExceeded` для реального >64 MiB не тестировался
  (проверка первой строкой до чтения; много-мегабайтная аллокация в тестах не
  нужна); match-копирование побайтовое (не оптимизировано по скорости);
  `compress` на несжимаемых данных добавляет небольшой overhead (выбор
  сжатое/несжатое — T-039b).
Основание: T-039 (`docs/TASKS.md`: сжатие/упаковка ассетов; идеи легаси
packfile/kkrunchy/dispack), `docs/LEGACY_ANALYSIS.md` (§1: компактное
хранение ассетов). Зависит от T-012 (`3PAK` v1) — интеграция в `3PAK` будет
T-039b; здесь — самостоятельный проверенный кодек.

## Цель
Новый zero-dependency модуль `3tone/rust/src/compress.rs`: собственный
**детерминированный lossless LZ-кодек** (формат в духе LZ4 block: токены
литералов/back-reference с 2-байтовым offset, окно 65535) с API
`compress(&[u8]) -> Result<Vec<u8>, CompressError>` и
`decompress(&[u8], max_output: usize) -> Result<Vec<u8>, CompressError>`,
строгой валидацией повреждённых данных (без паник/OOM/overflow), лимитами
и тестами на реальных/синтетических данных. Формат документируется в module
docs (магия/версия/байты) и версионирован.

## Объём (новый файл `3tone/rust/src/compress.rs` + одна строка
`pub mod compress;` в `lib.rs`; другие файлы не трогать)
1. **Формат (задокументируй точно, little-endian)**:
   - Заголовок: magic `b"3LZ1"` (4 байта), версия `u8` = 1 (или версия в
     магии; реши и задокументируй), `uncompressed_len: u64` LE (или u32?
     — лучше u64 с проверкой `usize`/лимита; при декодировании проверить
     `<= max_output` и `<= MAX_DECOMPRESSED_BYTES` до аллокации), опционально
     `stored_len`? (можно без него: входной срез уже известен; но проверка
     точного потребления всех байт обязательна).
   - Поток последовательностей: токен `u8`: старшие 4 бита = literal_len
     (0..15; если 15 — читать дополнительные байты 255.. с добавлением, пока
     байт == 255), затем `literal_len` байт литералов; младшие 4 бита =
     match_len минус 4 (0..15; если 15 — доп. байты аналогично), затем
     `offset: u16` LE (1..=65535, не 0; offset <= текущая длина output),
     затем `match_len = nibble + 4 + extra` байт копируются побайтно/с
     перекрытием (overlap copy корректен: `out.push(out[out.len()-offset])`).
     Последняя последовательность: только литералы (после них конец потока;
     если после литералов остались байты — это offset/match? Определи
     формально: либо length header содержит число последовательностей, либо
     завершающий токен с match_len==0 не имеет offset; выбери простой
     однозначный формат: например, заголовок + `num_sequences: u32`/u64 или
     финальный токен с literal_len и отсутствием offset, когда достигнут
     uncompressed_len; лучше: **число последовательностей** `u32` в
     заголовке, тогда каждая последовательность кроме последней имеет match,
     последняя — только литералы? Проще: каждая последовательность имеет
     offset+match, но последняя может иметь match_len==0 (нижний ниббл 0 +
     extra? тогда match_len = 4, нельзя 0). Вариант: в заголовке
     `literal_tail_len`? Или LZ4-стиль: поток заканчивается, когда output
     достиг `uncompressed_len`; последняя последовательность — только
     литералы (токен с literal nibble, без offset/match), decoder после
     literals проверяет `out.len()==uncompressed_len` и `input_pos==input.len()`;
     если literal_len>0 и после литералов output ещё не достигнут
     uncompressed_len — это ошибка (нет offset). Так однозначно: decoder
     читает токен, литералы; если out.len() == uncompressed_len -> конец
     (требуется pos==input.len(), иначе TrailingBytes); иначе читать
     offset+match (match_len>=4), проверить границы. Encoder всегда
     завершает литеральным хвостом (возможно нулевой длины? последний токен с
     0 литералов? если output закончился ровно на match — нужно ли добавить
     пустой токен? decoder по достижении output_len остановится; но тогда
     encoder не должен писать лишний токен; определи: encoder пишет
     последовательности; если последняя была match и output достиг len,
     поток заканчивается без финального literal-токена; decoder после match
     проверяет output_len: если достиг — конец, иначе читает следующий токен.
     Это проще и компактнее; задокументируй и проверь тестами, включая
     случай, когда данные заканчиваются матчем.)
   - `compress`: greedy LZ77 с hash-таблицей 4-байтовых последовательностей
     (например 4096/8192 записей `u32`), окно 65535, max match length
     ограничен (например 65535+? или 65535; учитывая nibble+ext bytes любой
     длины, но ограничь `MAX_MATCH=65535` или 65535+18? — проще 65535;
     проверь, что декодер поддерживает extra bytes до лимита; ограничь
     match_len <= MAX_MATCH и проверь); минимальный матч 4; если матч не
     найден — литерал; детерминированно (без RandomState/времени); всегда
     проверять, что `compress` на несжимаемых данных даёт результат не
     хуже? (LZ4-like даёт небольшой overhead; можно вернуть `compress`
     как есть, а выбор «сжатое/несжатое» — в T-039b; либо `compress_best`
     не нужен). Проверить `input.len() <= MAX_INPUT_BYTES` (например
     64 MiB или 256 MiB? выбери разумный лимит и задокументируй; u64 length;
     checked arithmetic; try_reserve для выхода -> AllocationFailed).
   - `decompress`: проверять магию/версию/длину заголовка/`uncompressed_len
     <= max_output` и `<= MAX_DECOMPRESSED_BYTES` до аллокации; `max_output`
     лимит (если `uncompressed_len > max_output` -> `OutputLimitExceeded`);
     try_reserve; читать токены с checked-арифметикой/границами; проверять
     offset != 0 && offset <= out.len(); перекрывающиеся копии; проверять
     literal_len/match_len/extra-byte loops (защита от переполнения,
     бесконечных 255? вход ограничен, но extra length может overflow u64/usize
     -> Overflow); после завершения проверить `out.len() == uncompressed_len`
     и `pos == input.len()` (иначе ошибка); пустой вход -> ошибка
     (InvalidFormat/Truncated); на любых входах — `Result`, никаких паник/
     OOM (выделение ограничено max_output/MAX_*).
2. **Ошибки** `CompressError` (`Debug + Clone? Eq? Display + Error`):
   `InvalidMagic`, `UnsupportedVersion(u8)`, `Truncated`, `InvalidFormat`/
   `InvalidToken`, `InvalidOffset`, `LengthMismatch`, `TrailingBytes`,
   `OutputLimitExceeded`, `InputLimitExceeded`, `Overflow`,
   `AllocationFailed` (или эквивалент); без паник.
3. **Тесты** (`#[cfg(test)]`, строгие):
   - roundtrip: пустой, 1 байт, короткие строки, `"aaaaaaaa..."` (тысячи
     одинаковых байт), повторяющиеся паттерны, все 256 байт, текст,
     псевдослучайные данные (детерминированный LCG), данные 100–300 KiB;
     проверка `decompress(compress(x), limit) == x`, `compress` детерминирован
     (два вызова равны), заголовок/версия корректны; для повторяющихся данных
     `compressed.len() < input.len()/4` (разумный порог);
   - границы: точный `max_output == len` ok, `max_output == len-1` ->
     OutputLimitExceeded; пустой/битый вход -> ошибка; неверная магия/версия;
     обрезанный заголовок/токен/литералы/offset; offset=0; offset > out.len();
     match выходит за `uncompressed_len`; лишние байты после завершения
     (`TrailingBytes`); некорректный extra-length overflow (подделанный вход
     с множеством 255 байт) -> ошибка без паники; очень большой заявленный
     `uncompressed_len` > limit -> OutputLimitExceeded до аллокации;
     `decompress` не паникует на случайных/мутированных входах (набор
     детерминированных искажений compressed-байтов);
   - overlap copy (`offset=1`, длинный match) корректен; match в конце без
     финального literal-токена (если реализовано) — проверить специально;
   - `CompressError: Display + Error`; без `#[allow]`/`unsafe`/`unwrap()`/
     `expect()`/`panic!` в библиотечном коде; MSRV 1.70; `cargo test --lib`
     зелёные; `cargo clippy --lib --tests -- -D warnings` — 0 ошибок.
4. **Оформление**: doc-комментарии на английском; полная спецификация формата
   (заголовок/токен/extra bytes/условия завершения) в module docs. Файлы
   только `compress.rs` + строка в `lib.rs`; не трогай docs/CHANGELOG/README/
   pack.rs/другие модули. Локально: rustfmt, `cargo test --lib compress::`,
   `cargo test --lib`, `cargo check`, `cargo clippy --lib --tests -- -D
   warnings`. Полные гейты не запускай. Отчёт по Agents.md с временем,
   форматом/порогами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `compress.rs`/
  `lib.rs`.
- «Сжатие» без реального LZ-алгоритма (только RLE/копирование или
  недетерминированный выход), декодер без проверки границ/offset/длины/
  max_output (паника/OOM/overflow на битом входе), формат без документации/
  версии, тесты только на happy path/маленьких строках.
- Игнорирование `max_output`, аллокация по заявленной длине до проверки,
  паника на `offset=0`/overlap/огромных extra bytes.

## Не-цели
- Интеграция в `3PAK`/изменение формата пака (T-039b — v2 с флагом
  сжатия, CRC, обратная совместимость), CLI-команды compress/decompress,
  Huffman/range coder (следующие шаги при необходимости), SHA/подписи.
