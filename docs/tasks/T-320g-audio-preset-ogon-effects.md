# T-320g — AUDIO-001g: DSP-эффекты в AudioPreset/AudioGraph + OGON-кодек пресета

Контекст: T-320e добавил в `audio_nodes.rs` `DelayProcessor`/`ReverbProcessor`/
`CompressorProcessor`/`LimiterProcessor` (real-time safe, валидация, тесты);
`audio_graph.rs` имеет `AudioStage`/`AudioSourceStage`/`AudioMixerSource`/
`AudioPreset` (JSON-only) и сборку графа. Нужно добавить эффекты в граф/
пресеты и OGON-кодек пресета (OGON-first, zero-soft-vendor: собственная
аудио-система; без внешних DAW).

## Файлы (только этот)
- `3tone/rust/src/audio_graph.rs`
Без правок lib.rs/других rust/src (editor — T-327b; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; navgrid.rs —
T-324f; material.rs — T-318d; gltf.rs — T-326h; image.rs — T-326i;
audio_nodes.rs готов), docs, git.

## Задача
1. Изучить `audio_graph.rs` (`AudioStage`, `AudioSourceStage`, `AudioMixerSource`,
   `AudioPreset`, `build`, JSON-сериализация/валидация) и эффекты
   `audio_nodes.rs` (T-320e).
2. Расширить `AudioStage`/`AudioPreset` аддитивно этапами эффектов:
   - `Delay { delay_seconds, feedback, mix }` (лимиты/валидация как в
     DelayProcessor; при build в AudioGraph создаётся DelayProcessor),
     `Reverb { room_size, decay, damping, mix }`, `Compressor { threshold_db,
     ratio, attack_ms, release_ms, knee_db, makeup_gain_db, stereo_link }`,
     `Limiter { ceiling_db, release_ms }` (или эквивалентные поля/имена,
     согласованные с audio_nodes.rs плюс JSON-совместимость существующих
     пресетов); `AudioStage` новые варианты не ломают существующие матчи/
     JSON (обновить все места в audio_graph.rs, ошибки/лимиты typed
     AudioGraphError).
   - `build()` подключает соответствующие processors в bus/граф в
     детерминированном порядке; process остаётся real-time safe (prepare
     выделяет буферы эффектов, process не аллоцирует); существующие
     preset-тесты/рендер работают.
3. OGON-кодек `AudioPreset`:
   - `to_ogon_string/from_ogon_string` (+ document функции) формат
     `"3tone.audio.preset"`, schema 1, canonical/детерминизм, round-trip
     всех полей (spec/sample_rate/channels/sources/stages/buses/gain/mute/
     solo/эффекты/параметры), JSON reject (файловый JSON остаётся только
     legacy-внешний? для AudioPreset добавить OGON как основной путь, JSON
     API не удалять, но `from_ogon_string` JSON отвергает), строгая
     валидация неизвестных/отсутствующих/дублирующихся полей/типов/NaN/
     Inf/диапазонов/лимитов (размер/число этапов/источников/шин).
   - Тесты: round-trip OGON для пресета с каждым новым эффектом,
     canonical/детерминизм, JSON reject/битые/неизвестные/лимиты/NaN;
     build графа с эффектами → render_to_asset/render_to_wav (несколько
     секунд, finite/не тишина/эффект меняет сигнал: delay слышен, limiter
     ограничивает peak, compressor снижает громкий, reverb хвост), chunked/
     block независимость? (render_to_asset фиксированный), ошибки
     параметров/эффектов при build; существующие тесты audio_graph (JSON
     пресеты и т.п.) зелёные.
4. Проверки: `cargo test --lib audio_graph::`, `cargo test --lib
   audio_nodes::`, `cargo test --lib dsp::`, `cargo check`, `rustfmt
   --edition 2021 src\audio_graph.rs`, clippy по audio_graph.rs; полные
   гейты не запускать. Без unwrap/expect/TODO/new allow; zero-deps; MSRV
   1.70; safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
