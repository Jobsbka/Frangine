# T-299b — LIMITS-AUDIO: поднять лимиты аудио (free `cheapseek/iceman-contributor-free`)

Причина: `docs/LIMITS_AUDIT.md` §6: WAV 64 МБ (~5–6 мин stereo 48k),
channels 8, шины 32/глубина 8, mixer 64, stages 256, клип 30 мин — тесно
для продакшн-аудио.

## Ограничения
- Файлы (только они): `3tone/rust/src/audio_asset.rs`,
  `3tone/rust/src/audio_graph.rs`, `3tone/rust/src/audio_nodes.rs`,
  `3tone/rust/src/audio_bridge.rs` (без audio.rs/lib.rs/main/examples/docs/
  git; другие агенты правят collab/location_ops, rig, render/dialogue/dsl).
- Zero-deps, safe Rust, MSRV 1.70; real-time инварианты сохранить
  (никаких аллокаций в process/render hot-path); production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. `audio_asset.rs`: `MAX_WAV_BYTES` 64 MiB → **512 MiB**;
   `MAX_SAMPLE_RATE` 192_000 → **384_000**; `MAX_CHANNELS` 8 → **16**;
   `MAX_BLOCK_SIZE` 4096 → **16_384** (согласовать с audio.rs;
   MIN_* оставить); проверить переполнения размеров буферов/семплов.
2. `audio_graph.rs`: `MAX_AUDIO_PRESET_STAGES` 256 → 1024;
   `MAX_AUDIO_MIXER_SOURCES` 64 → 256; `MAX_AUDIO_BUSES` 32 → 128;
   `MAX_AUDIO_BUS_DEPTH` 8 → 16; `MAX_AUDIO_BUS_NAME_LEN` 64 → 128;
   `MAX_AUDIO_PRESET_PATH_LEN` 1024 → 4096 (если путь не ломает
   совместимость; safety-лимит памяти оставить); `MAX_AUDIO_BUS_GAIN`
   64 → 256 (finite/overflow проверки сохранить).
3. `audio_nodes.rs`: `MAX_MIXER_SOURCES` 256 → 1024; `MAX_CLIP_FRAMES`
   30 мин @48k → **2 часа** (48_000*60*120; проверить проверку длины/памяти
   без гигантских аллокаций в тестах); `MAX_OSCILLATOR_AMPLITUDE` 16 → 64;
   `MAX_GAIN` 64 → 256.
4. `audio_bridge.rs`: `MAX_BRIDGE_CHAIN_STAGES` 256 → 1024;
   `MAX_BRIDGE_MIXER_INPUTS` 64 → 256; `MAX_BRIDGE_CLIP_PATH_BYTES`
   1024 → 4096.
5. Тесты: обновить старые граничные тесты символически/под новые константы;
   добавить проверки новых границ (ровно min/max и max+1 → typed error),
   WAV с 16 каналами/384k (минимальный валидный буфер, не 512 МБ),
   preset/mixer/bus/клип/oscillator/gain новых значений, bridge-цепочки;
   без гигантских аллокаций; детерминизм; benchmark-smoke без `Instant`.
   Real-time тесты/hot-path проверки не ослаблять.
6. Проверки: `cargo test --lib audio_asset::`, `audio_graph::`,
   `audio_nodes::`, `audio_bridge::`, `cargo check`, `cargo clippy
   --all-targets -- -D warnings` (0 ошибок в ваших файлах; внешние
   игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md;
   без мусора/отчётов в repo.
