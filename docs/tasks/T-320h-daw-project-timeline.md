# T-320h — AUDIO-001h: DAW-ядро (DawProject/аранжировка/OGON/сведение в MIDI+WAV) в midi.rs

Контекст: CJM-скоркарта (`docs/ROLES_CJM_GAPS.md`): Audio-станция/DAW —
слабая стадия; zero-soft-vendor — только собственная встроенная система.
Есть `midi.rs` (SMF parse/writer, MidiTimeline/Sequencer, offline-синтез
`render_midi_to_pcm`/`write_wav`), `audio_graph.rs` (AudioPreset/эффекты),
но нет модели DAW-проекта: треки/клипы на таймлайне, mute/solo/gain/pan,
аранжировка и детерминированный миксдаун. Нужно production-ядро в `midi.rs`
(zero-deps, лимиты, typed-ошибки, OGON-first, тесты).

## Файлы (только этот)
- `3tone/rust/src/midi.rs`
Без правок lib.rs/других rust/src (game.rs готов T-321a; particles.rs —
T-333a; ai.rs — T-324e; physics.rs — T-325f; gltf.rs — T-326h;
material_graph.rs+lib.rs — T-338b4; audio_graph.rs готов T-320g; render.rs —
T-322a; examples/editor/* — T-330c), docs, git.

## Задача
1. Изучить `midi.rs` (`MidiFile`/`MidiTrack`/`MidiEvent`/`MidiMessage`/
   `MidiMeta`/`TempoMap`/`render_midi_to_pcm`/`write_smf`/ошибки/лимиты/
   тесты) и `ogon.rs`.
2. Добавить аддитивно (typed `DawError` или расширение с Display/Error):
   - Модель DAW-проекта (имена/структура на усмотрение, но задокументируй):
     `DawProject { name, division (ticks/quarter, валидный u16),
     tempo_map/initial_bpm, tracks: Vec<DawTrack>, master_gain? }`;
     `DawTrack { name, channel (0..=15), gain (0..=4?), pan (-1..=1),
     muted, solo, clips: Vec<DawClip> }`; `DawClip { name?, start_tick
     (>=0), repeat (1..=N лимит), length_ticks?/loop end?, track:
     MidiTrack/события с delta-тиками }`. Валидация: конечные числа,
     диапазоны, лимиты треков/клипов/событий/тиков/длины/repeat/строк,
     отсутствие переполнений (checked u64), уникальность/непустые имена
     в разумных пределах, события клипа валидны (как MidiFile), каналы/
     программы согласованы; ошибки typed.
   - Аранжировка/сведение:
     - `DawProject::validate()`;
     - `to_midi_file(&self) -> Result<MidiFile, DawError>` (флаттен
       аранжировки: темповые события/division, клипы с repeat/offset
       converts delta→absolute→delta, track gain/pan/mute/solo → CC7/CC10
       или отдельные дорожки/микшер; задокументируй точную семантику;
       детерминированный порядок событий при равных тиках — по индексу
       трека/события; format 0/1 корректный; пустой проект → typed ошибка
       или пустой валидный MidiFile — задокументируй);
     - `render_to_pcm(&self, options: &MidiRenderOptions) -> Result<PcmRender,
       DawError/MidiAudioError>` — использует существующий offline-синтез
       (или мульти-рендер треков с микшированием по gain/pan/mute/solo,
       если нужно для микшера; сумма детерминированная, без NaN/переполнений,
       лимиты длительности/сэмплов);
     - `write_wav(&self, path, options)` — атомарная/корректная запись WAV
       через существующий путь (ошибки/лимиты);
     - `import_midi_file(file: &MidiFile, name?) -> Result<DawProject,
       DawError>` (format 1 multi-track → DAW треки/клипы; format 0 →
       один трек; темп из meta; каналы/события; лимиты). Round-trip
       import→to_midi_file→render эквивалентен по нотам/таймингу (допустимые
       отличия задокументируй).
   - OGON-кодек `DawProject`: `to_ogon_string/from_ogon_string` (+ document),
     формат `"3tone.audio.daw_project"`, schema 1, canonical/детерминизм,
     round-trip всех полей/треков/клипов/событий/меты/настроек; JSON reject,
     строгий разбор (один узел, обязательные/неизвестные/дубликаты/битые
     типы/NaN/Inf/переполнения/лимиты размера и чисел → typed ошибка),
     валидация после импорта; лимит размера OGON (напр. 1 MiB).
   - Тесты: валидация модели (границы/NaN/лимиты/дубликаты/overflow);
     OGON round-trip/canonical/JSON reject/битые/unknown/missing/лимиты;
     to_midi_file: один/несколько треков, repeat-клипы, offset, mute/solo,
     gain/pan, детерминизм байтов SMF; render_to_pcm/render_to_wav:
     непустой конечный сигнал, mute → тишина/тише, solo, gain влияет на
     амплитуду, длительность/лимиты, детерминизм; import_midi_file
     round-trip (ноты/тайминг/темп) + format 0/1; пустой/невалидный
     проект → typed ошибки; существующие 33+ тестов midi зелёные.
   Без unwrap/expect/panic/TODO/новых allow в production-коде; zero-deps;
   MSRV 1.70; safe Rust.
3. Проверки: `cargo test --lib midi::`, `cargo check`, `rustfmt --edition
   2021 src\midi.rs`, clippy по midi.rs; полные гейты не запускать. Если
   общий crate временно ломается чужими WIP — проверь модуль изолированно
   и сообщи в отчёте.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (DAW UI/редактор волн/автоматизация —
позже). Без коммитов/push.
