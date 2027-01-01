# T-320a — AUDIO-001a: MIDI Standard MIDI File (SMF) parser + sequencer core

Контекст: `docs/ROLES_CJM_GAPS.md` (T-320 P1): аудио-пайплайн не умеет MIDI/
секвенсоры; композитор/audio implementer не может импортировать MIDI и
проигрывать ноты событиями. Нужен production zero-deps SMF parser и
детерминированный sequencer core в новом модуле (без зависимостей); синтез/
интеграция с `audio_graph.rs` — следующей задачей.

## Файлы (только эти)
- `3tone/rust/src/midi.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod midi;`)
Без правок других rust/src, editor, docs, git. (Проверить, что lib.rs не
занят другим агентом перед редактированием; если занят — подождать/сообщить.)

## Задача
1. `midi.rs`:
   - SMF format 0/1 (format 2 → typed UnsupportedFormat или поддержать
     независимые треки — выбери и задокументируй), header `MThd`
     (length>=6, format, ntrks, division: ticks per quarter note; SMPTE
     division → typed Unsupported или поддержать с fps; лимиты треков/
     событий/размера файла/delta), tracks `MTrk` (chunk length/границы),
     variable-length quantity (1..4 байта, переполнение/обрыв → ошибка),
     running status, meta events (0xFF: tempo 0x51, end-of-track 0x2F,
     time signature 0x58, key signature 0x59, text/lyrics/name 0x01..0x09
     опционально), sysex (0xF0/0xF7) — skip с проверкой длины или typed;
     channel voice messages: note off 0x80, note on 0x90 (velocity 0 = off),
     polyphonic key pressure 0xA0, control change 0xB0, program change 0xC0,
     channel pressure 0xD0, pitch bend 0xE0 (14-bit centered 0x2000);
     typed `MidiError` (`Display`/`Error`: InvalidHeader/InvalidChunk/
     UnexpectedEof/InvalidVlq/InvalidStatus/UnsupportedFormat/
     UnsupportedDivision/LimitExceeded/InvalidMeta/InvalidData...).
   - Публичная модель: `MidiFile { format, division, tracks: Vec<MidiTrack>
     }`, `MidiTrack { events: Vec<MidiEvent>, name? }`, `MidiEvent {
     delta_ticks: u32, kind: MidiEventKind }` или абсолютные тики; meta
     tempo map (`TempoEvent { tick, microseconds_per_quarter }` — дефолт
     500000), `MidiMessage` типизированные ноты/CC/pitchbend/program;
     конверсия tick→seconds через tempo map (f64/f32 с проверками/
     ограничениями; детерминированно; `ticks_to_seconds(tick)`/`tempo_map`),
     опционально `merge_tracks`/`to_note_events` (NoteOn+NoteOff пары с
     duration/velocity/track/channel; незакрытые ноты закрываются на
     конце трека или typed? зафиксируй контракт и покрой тестами).
   - Sequencer core: детерминированный `MidiSequencer`/`Timeline` над
     `MidiFile`: события, отсортированные по (tick, track_index, event_index)
     (стабильный порядок), воспроизведение по времени/шагам:
     `advance_seconds(dt)`/`next_events(until_seconds)` → события в
     хронологическом порядке, loop/seek/reset, лимиты; либо простой
     `MidiTimeline::events_between(start_sec, end_sec)`; тесты
     детерминизма/порядка/темпо-карты (смена темпа в середине).
   - Тесты: сгенерировать валидные SMF байты программно в тестах (format 0
     и format 1 с несколькими треками, running status, vlq 1..4 байт,
     tempo change, note on/off, velocity 0, CC, program, pitch bend,
     poly pressure, channel pressure, meta text/EOT, sysex skip), проверить
     парсинг/секунды/сортировку/NoteOn-Off пары/loop/seek; ошибки: обрезанный
     файл/чужой magic/битый chunk length/vlq>4/неизвестный status/лимиты/
     format 2/невалидный темп 0/размер > лимита; большие delta без
     переполнения; без паник/unwrap/expect/TODO/новых allow; zero-deps,
     MSRV 1.70, safe Rust.
2. Проверки: `cargo test --lib midi::`, `cargo check`, `rustfmt --edition
   2021 src\midi.rs src\lib.rs`, clippy по своим файлам при возможности;
   полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
