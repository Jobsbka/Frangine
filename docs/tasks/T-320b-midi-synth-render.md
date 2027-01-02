# T-320b — AUDIO-001b: MIDI→audio offline-рендер (синтезатор) в midi.rs

Контекст: T-320a сделал `midi.rs` (SMF parser, TempoMap, MidiTimeline,
MidiSequencer, note pairs). Нужно превратить MIDI в звук без внешних
зависимостей: детерминированный offline-синтез в PCM/WAV для предпросмотра,
тестов и будущего DAW-редактора (zero-deps, safe Rust, лимиты).

## Файлы (только этот)
- `3tone/rust/src/midi.rs`
Без правок lib.rs (уже `pub mod midi;`), других rust/src (ga_dcc.rs,
locale.rs, репозиторий editor — другие агенты), docs, git.

## Задача
1. В `midi.rs` добавить (аддитивно, с docs/тестами, typed ошибки):
   - `SynthOptions`/`MidiRenderOptions`: sample_rate (например 22050/44100,
     диапазон 8000..=96000), channels (1/2), master_gain (0..=4),
     max_duration_seconds (лимит), max_samples/limit, waveform/instrument
     (Sine/Triangle/Saw/Square? или простой выбор), attack/release/decay
     (ADSR с finite/лимитами), maybe loop count/offset.
   - `render_midi_to_pcm(file: &MidiFile, options: &MidiRenderOptions) ->
     Result<PcmRender, MidiError>` (или новый `MidiAudioError` с Display/
     Error + `From<MidiError>`): выборка событий через существующие
     `MidiTimeline`/`to_note_events`/`TempoMap`; полифонический синтез
     (несколько одновременных нот, сумма без клиппинга или soft-clip до
     [-1,1], DC-free), огибающая ADSR/attack-release (без щелчков на
     старте/конце), velocity 0..127 → амплитуда, note number → частота
     440*2^((n-69)/12), pitch bend (±range semitones, clamp), program
     change игнорируется или выбирает простой тембр (задокументируй),
     control change 7/10 volume/pan опционально (или игнорировать явно),
     channels: mono mix или stereo pan (constant-power/linear).
   - `PcmRender { sample_rate, channels, samples: Vec<f32> (interleaved),
     duration_seconds, max_peak, note_count, ... }` + helper
     `to_wav_bytes`/`write_wav`? (использовать существующий
     `audio_asset::AudioAsset`/WAV writer, если API подходит — иначе
     вернуть PCM и отдельный helper `to_audio_asset`/`to_wav_bytes` с
     корректным RIFF PCM16/f32; проверить существующий audio_asset).
   - Лимиты/безопасность: пустой файл/нет нот → валидная тишина или typed
     ошибка (задокументируй), слишком длинный рендер → LimitExceeded до
     аллокации/во время checked; NaN/Inf/деление на 0/отрицательные
     параметры → typed ошибка; без паник/переполнений; детерминизм
     (повторный рендер байт-в-байт/сэмпл-в-сэмпл); производительность:
     разумно для 1..30 сек (без O(N^2) на сэмпл; можно предвычислять
     активные голоса).
   - Тесты (генерировать SMF в тестах или использовать helper T-320a
     тестов): одна нота A4 (440Hz) — проверить частоту по zero-crossing/
     автокорреляции или спектральному бину (без FFT — zero-crossings/
     средняя энергия), длительность по темпу/нотам; две ноты/аккорд
     (polyphony/сумма); velocity влияет на амплитуду; pitch bend меняет
     частоту; tempo change меняет длительность; loop/offset; mono/stereo;
     clipping/peak<=1; ADSR не даёт NaN/щелчков (первый/последний сэмпл
     около 0); silence/empty; лимиты/ошибки параметров (NaN/Inf/отриц./
     слишком большой sample_rate/длительность/каналы); детерминизм;
     round-trip WAV через audio_asset (если делаем WAV). Без unwrap/expect/
     panic/TODO/новых allow в production-коде; zero-deps; MSRV 1.70;
     safe Rust.
2. Проверки: `cargo test --lib midi::`, `cargo check`, `rustfmt --edition
   2021 src\midi.rs`, clippy по midi.rs при возможности; полные гейты не
   запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
