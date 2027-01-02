# T-320j — AUDIO-001j: WASAPI capture/loopback (реальный вход/захват) + проверка realtime-вывода T-320i

Контекст: требование владельца — production-путь на реальном железе (Windows
WASAPI). `platform_wasapi.rs` уже содержит hand-written COM WASAPI
shared-mode **render** (`WasapiOutput`), `audio_graph.rs` — `RealtimeTransport`
(T-320i, ждёт фактической проверки), `main.rs` — CLI `audio-play-check`.
Нужно: (1) фактически проверить/починить realtime-вывод T-320i на реальном
WASAPI-устройстве (запусти `audio-play-check`, исправь реальные баги),
(2) реализовать **WASAPI capture + loopback** (захват с микрофона/устройства
ввода и системного loopback) с production-контрактом и CLI-проверкой на
реальном API. Zero-deps, FFI/unsafe только в platform_wasapi.rs, typed
ошибки, без паник, лимиты; существующий allow-лист platform_wasapi не
расширять без необходимости.

## Файлы (только эти)
- `3tone/rust/src/platform_wasapi.rs`
- `3tone/rust/src/audio_graph.rs` (только исправления T-320i по факту
  реального запуска; не ломать API)
- `3tone/rust/src/audio_bridge.rs` (если нужно для bridge/capture API)
- `3tone/rust/src/main.rs` (CLI `audio-capture-check`; сохранить чужие
  команды replay-diff/audio-play-check и владельческие правки)
Без правок shader.rs/platform_gl.rs/headless.rs/render.rs (T-333b),
image.rs (T-326k), cuda_particles.rs/lib.rs (T-333c), physics.rs (T-325f),
gltf.rs/assets.rs, material_graph.rs, examples/editor/*, docs, git.

## Задача
1. Проверка T-320i на реальном железе:
   - `cargo run -- audio-play-check <preset.ogon> --ms 250` (создай валидный
     OGON-пресет в `$env:TEMP`, напр. через `AudioPreset`/тестовый helpers или
     минимальный пресет с источником/слоем — изучи формат) на реальном
     WASAPI-устройстве этой машины; зафиксируй фактический вывод/stats
     (rendered_frames/callbacks/underruns/position/last_error) и exit code.
   - Если реальный запуск выявляет баги T-320i (WASAPI start/stop/stats,
     loop/position, транспорт, CLI) — исправь их в audio_graph.rs/
     platform_wasapi.rs/main.rs с тестами; если устройство недоступно —
     зафиксируй фактическую RU-ошибку/exit 2 (не выдумывай успех).
2. WASAPI capture/loopback в `platform_wasapi.rs`:
   - Изучить существующий COM-код (CLSID_MMDeviceEnumerator, IMMDeviceEnumerator
     GetDefaultEndpoint, IMMDevice Activate, IAudioClient Initialize/
     GetService/Start/Stop/GetBufferSize/GetCurrentPadding, vtable slots,
     Guid/WaveFormatEx, load_proc/COM release, ошибки).
   - Добавить shared-mode **capture**: `E_DATAFLOW_CAPTURE = 1` (или
     `AUDCLNT_STREAMFLAGS_LOOPBACK = 0x0002_0000` для loopback рендер-
     endpoint), IID_IAudioCaptureClient, vtable: GetBuffer (slot 3),
     ReleaseBuffer (4), GetNextPacketSize (5); `GetService` с
     IID_IAudioCaptureClient; poll-loop/реальное чтение пакетов
     (AUDCLNT_BUFFERFLAGS_SILENT → нули; флаги DATA_DISCONTINUITY ок),
     формат shared-mode (WAVE_FORMAT_IEEE_FLOAT 32-bit 1/2 ch или
     AUTOCONVERTPCM/SRC_DEFAULT_QUALITY как в render; sample rate/channels
     из spec 8000..=96000/1..=2? лимиты); Start/Stop/Reset?; ошибки через
     typed `PlatformError`/`last_error` (worker thread + канал как в
     render, либо синхронный API — выбери и задокументируй).
     Публичный API (напр. `WasapiCapture::new(spec, loopback: bool) ->
     Result<Self, PlatformError>`, `start()/stop()/read_frames(&mut
     dst)/stats()/last_error()/is_running()` или callback-стиль как у
     render; без аллокаций/блокировок в audio-потоке, буферы
     preallocated; Drop корректно останавливает/освобождает COM).
   - Тесты CPU/ошибок: невалидные spec (sample rate/channels/out-of-range),
     NotAvailable/ошибки устройства не паникуют, Drop/повторный start-stop,
     контракт тишины/флагов; COM-вызовы не тестируются без устройства —
     на реальном устройстве проверь CLI.
   - CLI `audio-capture-check --ms N [--loopback] [--sample-rate HZ]
     [--channels 1|2]` (N 50..=5000): открывает capture (default input или
     loopback), стартует, читает N мс, останавливает, печатает фактические
     stats (frames/peak/rms/zero_frames/last_error) и exit 0; если устройство
     недоступно/ошибка WASAPI — понятная RU-ошибка exit 2 (не паника); на
     не-Windows — NotAvailable; help/тесты аргументов/лимитов.
3. Проверки (фактические):
   - `cargo test --lib audio_graph::`, `cargo test --lib platform_wasapi::`
     или `cargo check`/изолированный прогон (если lib ломается чужими WIP —
     честно укажи; к моменту возврата gltf/cuda_particles могут ещё идти);
   - фактический запуск `audio-play-check` и `audio-capture-check`
     (loopback/микрофон, если устройство есть; если устройств нет — приведи
     реальный вывод ошибки);
   - rustfmt/clippy по своим файлам, MSRV 1.70 check; полные гейты не
     запускать. Без unwrap/expect/TODO в production-коде; zero-deps; safe
     Rust вне platform_wasapi.rs; не ломать существующие тесты render/
     WASAPI.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты (обязательно фактические выводы audio-play-check/
audio-capture-check и устройства), риски/что не покрыто (ASIO/мультиклиент/
event-driven — позже). Без коммитов/push.
