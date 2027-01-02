# T-320i — AUDIO-001i: Realtime-транспорт AudioGraph/DAW на WASAPI (без аллокаций в process) + CLI проверка

Контекст: требование владельца — production-путь на реальном железе
(Windows WASAPI), CPU/offline — только reference. Есть `platform_wasapi.rs`
(WASAPI shared-mode `WasapiOutput`, COM FFI, `AudioStats`, `last_error`),
`audio_graph.rs` (`AudioPreset`/`AudioGraph::prepare/process_block/
render_to_asset/render_to_wav` + эффекты T-320g), `audio_nodes.rs`
(`AudioProcessor` trait), `audio_bridge.rs`. Нет realtime-транспорта:
плеера/петли/позиции/переключения состояния без аллокаций и блокировок в
audio-thread, и проверки реального вывода на WASAPI. Нужно production-ядро
realtime-транспорта + факт. проверка на реальном устройстве/API.

## Файлы (только эти)
- `3tone/rust/src/audio_graph.rs`
- `3tone/rust/src/audio_bridge.rs`
- `3tone/rust/src/platform_wasapi.rs` (только если нужно добавить
  недостающий WASAPI-метод/исправить ошибку; НЕ откатывать существующий код;
  можно починить битые строки в затрагиваемых местах)
- `3tone/rust/src/main.rs` (CLI проверка)
Без правок render/shader/platform_gl/headless (T-322c), particles.rs
(T-333a), physics.rs (T-325f), material_graph.rs (T-338b4), cuda_grade.rs/
lib.rs (T-322d), examples/editor/*, docs, git. Не добавлять новых crate/
зависимостей; FFI/unsafe только в platform_*.rs; никаких новых `#[allow]`
вне существующего platform_wasapi (его allow-лист не расширять).

## Задача
1. Изучить `audio_nodes.rs` (`AudioProcessor` trait: prepare/process/
   reset/…), `audio_graph.rs` (`AudioGraph`/`AudioPreset`/`build`/
   `prepare`/`process_block` — есть ли аллокации/логика в process_block?),
   `platform_wasapi.rs` (`WasapiOutput::new/start/stop/stats/last_error`,
   как worker крутит процессор), `platform.rs` (`AudioOutput` trait,
   `create_audio_output`), `main.rs` CLI.
2. Realtime-транспорт (в `audio_graph.rs` или `audio_bridge.rs`, публичный
   API, typed ошибки с Display/Error; задокументируй контракт):
   - Обёртка `AudioGraph` как `AudioProcessor` для WASAPI (например
     `GraphProcessor`/`RealtimeAudioPlayer`): `prepare(spec)` (валидация/
     аллокации здесь), `process(output: &mut AudioBuffer)`/`process_block`
     **без аллокаций, блокировок, println, паник**; состояние транспорта
     (playing/paused/stopped, позиция в кадрах/секундах, loop range
     (start/end frames) с валидацией finite/>=0/end>start/лимиты,
     underrun/overrun/processed_frames счётчики, текущий preset/tempo?),
     методы управления (play/pause/stop/seek/set_loop/clear_loop — с
     атомарными/проверяемыми операциями; если управление из другого потока,
     используй lock-free/atomic/каналы без блокировок в audio-thread;
     задокументируй модель потокобезопасности), детерминизм при одинаковой
     последовательности блоков (loop wrap/clamp, seek), ошибки (невалидный
     preset/spec/границы/не подготовлен/переполнение позиции/лимиты).
     Семантика: process заполняет `AudioBuffer` из `AudioGraph` (граф уже
     готовит процессоры в prepare, эффекты/источники рендерятся в блок),
     продвигает позицию/loop; при stop — тишина; при pause — тишина без
     продвижения (или по контракту); underrun/ошибки не паникуют.
   - Публичный helper для WASAPI/backends: `start_wasapi`/`audio_output`
     (под `#[cfg(target_os = "windows")]`): создать `WasapiOutput` с
     транспортом, вернуть handle/управление (play/pause/stop/stats/
     last_error) с типизированными ошибками; на не-Windows — честная
     NotAvailable ошибка. Не ломать существующий `WasapiOutput` API/тесты.
   - CLI в `main.rs`: команда (например `audio-play-check <preset.ogon>
     [--ms N]` или `audio-realtime-check <preset.ogon> [--ms N]`): читает
     OGON-пресет (`AudioPreset::from_ogon_string`, лимит размера), строит
     транспорт/граф, запускает на реальном WASAPI (если доступно) на
     N мс (лимит напр. 50..=5000), останавливает, печатает фактические
     stats (frames/callbacks/underruns/position/last_error) и exit 0;
     при отсутствии аудио-устройства/ошибке WASAPI — понятная RU-ошибка
     exit 2 (не паника); проверка аргументов/JSON/лимитов. help RU.
     Если реальное устройство в среде недоступно — CLI/тест должны честно
     вернуть exit 2 с сообщением, приведи фактический вывод.
3. Тесты (cargo):
   - realtime-транспорт CPU-блоки: play/pause/stop/seek/loop (позиция,
     тишина в pause/stop, wrap loop, конец без loop), процесс без аллокаций
     (структурно: повторное использование буферов; если есть тест-хук —
     проверь отсутствие роста capacity/аллокаций), детерминизм двух прогонов
     с одинаковыми блоками (байты/значения совпадают), ошибки параметров/
     границ/неподготовленный процессор/NaN в loop/overflow; process_block
     vs render_to_asset для одного блока согласован? (если применимо);
     существующие тесты audio_graph/audio_nodes/audio_bridge зелёные.
   - CLI: help/неверные аргументы/битый/JSON/oversized preset/отсутствующий
     файл → exit 2 RU; временные файлы чистятся; реальный запуск на WASAPI
     (если устройство есть) — фактический вывод.
   - `rustfmt` по своим файлам, clippy по своим файлам (изолированно если
     общий crate ломается чужими WIP — честно сообщи); MSRV 1.70 check;
     полные гейты не запускать. Без unwrap/expect/TODO в production-коде.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты (включая фактические результаты CLI на WASAPI/ошибку
устройства), риски/что не покрыто (захват/loopback, стриминг — позже).
Без коммитов/push.
