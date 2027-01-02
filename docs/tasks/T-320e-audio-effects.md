# T-320e — AUDIO-001e: DSP-эффекты (delay/reverb/compressor/limiter) в audio_nodes.rs

Контекст: аудио-ядро имеет генераторы/фильтр (`BiquadProcessor`), gain/pan/
mixer, граф/шины/пресеты; нет базовых эффектов микшера (delay, reverb,
compressor, limiter), нужных audio implementer/mixer (T-320 P1). Нужно
добавить production-процессоры в `audio_nodes.rs` (real-time safe: без
аллокаций/локов/паник в `process`, подготовка в `prepare`, лимиты,
typed-ошибки, детерминизм, тесты).

## Файлы (только эти)
- `3tone/rust/src/audio_nodes.rs`
- `3tone/rust/src/dsp.rs` (только если нужны helper’ы/типы; без ломки API)
Без правок lib.rs/других rust/src (editor — T-338c4; gltf.rs — T-326g;
ai.rs — T-324e; physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4;
main/plugin/script_runtime — T-331b; render/shader/platform_gl/headless/
material — T-323e), docs, git.

## Задача
1. В `audio_nodes.rs` (реализуют `AudioProcessor`, стиль/ошибки как
   `Gain`/`BiquadProcessor`/`MixerProcessor`, ошибки через AudioNodeError/
   AudioError; лимиты):
   - `DelayProcessor`/`Delay` (delay_seconds/time, feedback 0..<1, mix/wet
     0..1, max delay limit/буфер выделяется в prepare по spec.sample_rate;
     process без аллокаций; stereo/channel handling; clamp/NaN-проверки;
     reset; getters/update parameters).
   - `ReverbProcessor`/`Reverb` (простой детерминированный Schroeder/FDN
     или комб/оллпасс фильтры: room_size/decay/damping/mix, preallocate в
     prepare, process без аллокаций, finite/limits, reset; не претендует
     на студийное качество, но стабильный/без взрыва при feedback<1).
   - `CompressorProcessor`/`Compressor` (threshold_db, ratio 1..=20,
     attack_ms/release_ms, knee_db? makeup_gain_db, stereo link; envelope
     follower без аллокаций; gain reduction getter; finite/limits).
   - `LimiterProcessor`/`Limiter` (ceiling_db/linear, release_ms, lookahead?
     минимум brickwall clamp/attack-release, без аллокаций; потолок выхода
     <= ceiling в пределах допуска; getter gain reduction).
   - Все: validate config (NaN/Inf/отрицательные/диапазоны/лимиты),
     prepare выделяет заранее (без Vec-аллокаций в process), process
     корректен для моно/стерео/разных block sizes (chunking), reset
     очищает состояние, детерминизм (тот же вход → тот же выход), без
     panic/overflow/NaN; zero-deps; MSRV 1.70; safe Rust; без
     unwrap/expect/TODO/новых allow в production.
2. Тесты в audio_nodes.rs: delay (импульс появляется через delay_seconds*rate,
   feedback затухает, mix=0 bypass, chunked vs single block identical,
   ошибки/limits/NaN), reverb (импульс даёт затухающий хвост, finite/
   bounded, room/decay меняют энергию, reset), compressor (тихий сигнал не
   сжимается, громкий выше threshold уменьшается по ratio/приблизительно,
   attack/release finite/bounded, stereo link, makeup), limiter (пики
   ограничены ceiling, тихий bypass, release, gain reduction getter),
   существующие тесты audio_nodes зелёные.
3. Проверки: `cargo test --lib audio_nodes::`, `cargo test --lib audio_graph::`,
   `cargo test --lib dsp::`, `cargo check`, `rustfmt --edition 2021` по
   своим файлам, clippy по своим файлам; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто (интеграция в AudioGraph preset/UI —
позже). Без коммитов/push.
