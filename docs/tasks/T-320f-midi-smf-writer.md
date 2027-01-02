# T-320f — AUDIO-001f: SMF writer (MidiFile → Standard MIDI File bytes)

Контекст: T-320a/b — SMF parser/sequencer/offline-синтезатор в `midi.rs`;
нет обратного экспорта MIDI (DAW/совместимость). Нужен детерминированный
SMF writer (zero-deps, лимиты, typed-ошибки, round-trip с парсером).

## Файлы (только этот)
- `3tone/rust/src/midi.rs`
Без правок lib.rs/других rust/src (editor — T-338c4; gltf.rs — T-326g;
ai.rs — T-324e; physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4;
main/script_runtime — T-331b; render/shader/platform_gl/headless/material —
T-323e; audio_nodes/dsp — T-320e; replay.rs — T-330d; locale.rs — T-327c),
docs, git.

## Задача
1. В `midi.rs` добавить `MidiFile::to_smf_bytes(&self) -> Result<Vec<u8>,
   MidiError>` (и/или `write_smf` с лимитом размера):
   - Формат 0/1: `MThd` (length 6, format 0/1, ntrks, division ticks/
     quarter; SMPTE/format 2 → typed Unsupported), `MTrk` с корректными
     `MTrk` length и событиями:
     - delta тики → VLQ 1..4 байта (delta >=0; сортировка/порядок событий
       по tick + исходному порядку; переполнение delta/VLQ → typed ошибка),
     - running status (опционально; можно писать всегда status byte — проще
       и валидно; задокументируй),
     - channel messages: NoteOff/NoteOn (velocity 0 для off можно или
       явный 0x80), CC, program, poly/channel pressure, pitch bend
       (14-bit clamp/центр 0x2000), корректные размеры данных,
     - meta events: tempo (TempoMap? при экспорте tempo meta из
       MidiEventKind::Meta? сохранить исходные meta, либо использовать
       TempoMap: минимум tempo change из событий/первого темпа; end-of-track
       0x2F в конце каждого трека), text/other meta, sysex 0xF0/0xF7 с
       length VLQ и данными,
     - делегирование/соответствие существующим типам `MidiEvent`/
       `MidiEventKind`/`MidiMessage`/`MetaEvent` (изучить модель T-320a).
   - Лимиты: размер файла/треков/событий/данных (как у парсера/TS),
     typed ошибки (Invalid/NonFinite/Overflow/LimitExceeded/Unsupported...).
   - Round-trip: `MidiFile::to_smf_bytes` → `MidiFile::parse` сохраняет
     format/division/треки/сообщения/времена/мета (эквивалентность по
     значениям; допустимые отличия задокументируй), `TempoMap`/timeline
     длительности совпадают; детерминизм байтов (повторный экспорт
     идентичен).
   - Тесты: format 0/1 round-trip, running status? (парсер умеет),
     velocity0 note-on → off, pitch bend края, meta tempo/time sig/key/
     text/EOT, sysex, VLQ границы (0/127/128/16383/…), пустой трек/много
     треков, ошибки (format 2/SMPTE/NaN/лимиты/слишком большие delta/
     overflow треков/событий), детерминизм, существующие 33+ тестов midi
     зелёные; без unwrap/expect/panic/TODO/новых allow; zero-deps;
     MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib midi::`, `cargo check`, `rustfmt --edition
   2021 src\midi.rs`, clippy по midi.rs; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
