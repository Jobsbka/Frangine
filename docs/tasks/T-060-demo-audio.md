# T-060 — Звук в DEMO-002 (`examples/arena_demo.rs`): аудиодвижок в оконном демо

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 13:27 GMT+3. Возвращено: 2026-12-30 13:28 GMT+3.
Длительность (факт): 1 мин.

## Результат приёмки
- `examples/arena_demo.rs`: `SharedAudio` (lock-free `AtomicU32` события
  UI_CLICK/ROUND_START/ORB/HIT/BOOST/WIN/LOSE, `AtomicBool` playing,
  `AtomicU32` громкость f32 bits clamp 0..=1/non-finite->0; Send+Sync),
  `DemoAudio` (`AudioProcessor`: prepare валидирует AudioSpec/сбрасывает
  состояние, process без аллокаций/локов/паник/println/unsafe, пул `[Voice;
  16]` с sine/square/triangle/LPCG-noise, sweep, attack/decay, delay, pan;
  все 7 событий одновременно = 16 голосов; свободный слот — первый, при
  полном пуле заменяется голос с минимальным remaining+delay; таблица тонов:
  UI click blip 1568Гц, round start арпеджио C5/E5/G5, orb 660→1320Гц, hit
  шум+низкий square 140→60Гц, boost 420→1500Гц, win мажор C5/E5/G5/C6, lose
  минор C5/Ab4/F4/C4; эмбиент при playing — три синуса 110/164.81/220Гц с LFO
  0.15Гц и фазовым сдвигом R; каналы: 1 — среднее L/R, >=2 — L/R + нули;
  master 0.9*volume; finite-проверка и clamp [-1,1]; reset).
- Интеграция: `create_audio_output(48000/2/256, DemoAudio)` до `host.run`,
  `start()`, `output` живёт до конца, `stop()` в конце/при ошибке; при
  Err/ошибке start — одно сообщение stderr и работа без звука; события из
  реальных мест: `draw_button` clicked -> UI_CLICK, start_new_round ->
  ROUND_START+playing, рост score -> ORB, уменьшение lives -> HIT, boost
  edge -> BOOST, phase Won/Lost -> WIN/LOSE, playing синхронизирован с
  состояниями (Menu/Paused/Result — false, Playing/Resume — true).
- 9 headless-тестов в примере (тишина idle, эмбиент, каждое из 7 событий +
  затухание до тишины, лимит пула голосов, NotPrepared/валидный spec/
  SpecMismatch, reset, mono/stereo/4ch/разная длина, детерминизм по битам,
  stress clamp/finite/экстремальный sample rate); `cargo test --example
  arena_demo` — 9 passed; `cargo clippy --example arena_demo -- -D warnings`
  — 0; `cargo test --lib` — 630 passed; локальный запуск окна — без
  stderr/ошибок, create_audio_output/start/stop прошли (звук не проверялся на
  слух).
- Риски/замечания: QUIT по-прежнему `std::process::exit(0)` (stop не
  вызывается; ОС освобождает WASAPI-поток), Linux/ALSA не проверялся,
  громкость 0.8/master 0.9 — константы; `unwrap_or(0)` в noise-пути —
  безопасный fallback для 24-битного значения (не `unwrap`).
Основание: обратная связь владельца по DEMO-002 (30.12.2026 13:25: «не
хватает звука (аудиодвижок вроде есть)»), `docs/DEMOS.md`; существующий
аудиодвижок (`audio.rs` `AudioSpec`/`AudioBuffer`, `audio_nodes.rs`
`AudioProcessor`/`AudioNodeError`, `platform.rs` `Platform::create_audio_output`
/ `AudioOutput::{spec,start,stop,last_error,stats}`). Зависит от DEMO-002b
(`examples/arena_demo.rs`), T-000/T-001 (аудио).

## Цель
Подключить реальный звук к нативному демо `examples/arena_demo.rs`:
фоновый эмбиент/музыкальная подложка + звуковые события (клики UI, старт
раунда, сбор орба, удар мины, boost, победа/поражение) через собственный
`AudioProcessor` без аллокаций/локов/паник в `process`. При недоступности
аудиоустройства демо продолжает работать молча (graceful fallback, без
паники). Дополнительно — unit-тесты процессора в примере (headless,
детерминированные) и чистка clippy.

## Объём (файл `3tone/examples/arena_demo.rs`; другие файлы не трогать,
если не требуется минимальная правка `3tone/rust/src/*` — только по
согласованию/отчёту, лучше без неё)
1. **Аудио-процессор** (внутри `arena_demo.rs`):
   - `SharedAudio`/`Arc` с атомарными флагами событий (`AtomicU32` битовая
     маска: `UI_CLICK`, `ROUND_START`, `ORB`, `HIT`, `BOOST`, `WIN`,
     `LOSE`, опционально `PAUSE`) и `AtomicBool`/`AtomicU32` флагом
     «раунд играет» (для эмбиента) и `AtomicU32` громкостью/битсами f32
     (по желанию; можно фиксированную громкость, но поле для будущего
     слайдера приветствуется). Методы `trigger(bit)`, `set_playing(bool)`,
     `take_events() -> u32` (swap(0)); всё Send+Sync.
   - `DemoAudio` реализует `AudioProcessor` (`prepare(spec)`, `process(&mut
     AudioBuffer)`, `reset()`; проверить точные сигнатуры/`AudioNodeError` в
     `audio_nodes.rs`): поля предвыделены (например, фиксированный массив
     `[Voice; 16]` с полями active/phase/phase_inc/remaining/total/gain/
     waveform — sine/square/triangle/noise-LCG), без `Vec`/`String`/локов в
     `process`; `prepare` валидирует `AudioSpec` и запоминает sample_rate/
     channels/block_size; `process`:
     * если не prepared -> `Err(AudioNodeError::NotPrepared)` (как у
       соседних процессоров);
     * читает события `take_events()` и запускает голоса в детерминированном
       порядке битов (свободный голос или замена самого старого/тихого —
       задокументируй; без случайности; фазы/частоты/длительности заданы
       таблицей: UI click — короткий высокий blip, round start — арпеджио/
       аккорд, orb — восходящий тон, hit — низкий шум/тон, boost — свист,
       win — мажорное арпеджио, lose — нисходящий минор);
     * если `playing` — тихий фоновый эмбиент (например, две/три синусоиды
       с медленной LFO/арпеджио, малая громкость), иначе тишина (кроме
       активных голосов событий);
     * микширует голоса в стерео (или моно/любое число каналов: 1 — моно,
       >=2 — L/R, остальные каналы 0; как в `SpatialProcessor`), применяет
       огибающую (attack/decay), master gain; clamp в `[-1, 1]`; проверить
       finite; без аллокаций/локов/паник/`println!`/`unwrap`;
     * `reset()` глушит голоса/сбрасывает фазы.
   - **Интеграция с платформой**: в `main`/`ArenaApp` создать
     `platform().create_audio_output(AudioSpec { sample_rate: 48_000,
     channels: 2, block_size: 256 } (или spec из платформы), Box::new(
     DemoAudio::new(shared.clone())))`; при Ok — `start()`, хранить
     `Box<dyn AudioOutput>` живым до конца `host.run`, в конце/при выходе
     `stop()` (Drop не обязателен, но аккуратно); при Err/start Err — не
     падать, продолжить без звука (можно один раз `eprintln!` в stderr /
     поле `audio_available`, без спама каждый кадр). Проверить, что
     `AudioOutput` можно создать до `host.run` и держать в `main` рядом с
     `host` (времена жизни/borrow checked).
   - **События из игры**: в обработчиках UI/состояний/шага `ArenaRun`
     вызывать `shared.trigger(...)`: клики кнопок меню/паузы/результата
     (если в `DockUiResponse`/`Ui` есть события нажатия — использовать
     `clicked()`/соответствующие `UiEvent`/`Response`; в текущем
     `arena_demo.rs` используется `DockUiResponse`? проверить фактический
     UI-код примера и вставить в реальные точки нажатия), `ROUND_START` при
     старте нового раунда, `ORB` при росте `score`, `HIT` при уменьшении
     `lives`, `BOOST` при нажатии Space/Shift (edge, не каждый кадр), `WIN`/
     `LOSE` при переходе фазы в Won/Lost; `set_playing(true)` в Playing,
     `false` в Menu/Result (или приглушать в Paused — реши/задокументируй).
2. **Тесты** (в `arena_demo.rs` `#[cfg(test)]`; помнить, что пример
   компилируется под `cargo test --all-targets`, тесты не должны требовать
   аудиоустройство):
   - `prepare` + `process` без событий и `playing=false` -> буфер тишины;
     `playing=true` -> ненулевой finite сигнал в разумных пределах;
   - каждое событие (`UI_CLICK`/`ORB`/`HIT`/`BOOST`/`WIN`/`LOSE`/`ROUND_START`)
     даёт ненулевой finite сигнал и затухает до тишины за конечное число
     блоков (не «залипает»); несколько событий в одном блоке не паникуют,
     используют несколько голосов; буферы разной длины/каналов (mono/stereo)
     обрабатываются; `process` до `prepare` -> `NotPrepared`; `reset`
     глушит; детерминизм (два процессора с одинаковыми событиями дают
     одинаковые сэмплы); clamp `[-1,1]`, нет NaN/Inf; повторные вызовы без
     утечек/паник (голоса ограничены).
   - Если тесты примера не запускаются `cargo test --all-targets` — проверить
     `cargo test --example arena_demo`; в отчёте указать фактические команды.
3. **Оформление/проверки**: doc-комментарии на английском; пример должен
   остаться clippy-pedantic чистым (`#![warn(clippy::all, clippy::pedantic)]`
   уже в файле): `cargo clippy --example arena_demo -- -D warnings` — 0,
   `cargo check --example arena_demo` — ok, `cargo test --lib` (630+) зелёные,
   `cargo test --example arena_demo` — тесты примера проходят; `rustfmt
   examples/arena_demo.rs`; без новых зависимостей/`unsafe`/`#[allow]`/
   `unwrap()` в горячем коде; MSRV 1.70. Если сможешь — локально запусти
   пример (окно/аудиоустройство могут быть недоступны — не блокируйся;
   сообщи, стартовал ли звук/был ли fallback). Полные гейты не запускай.
   Не делай commit. Отчёт по Agents.md с временем, событиями/синтезом,
   командами и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в горячем коде,
  `#[allow]`/`unsafe`/новые зависимости; звук только «на бумаге» (нет
  реального `AudioOutput`/`process`/событий); аллокации/локи/`println!` в
  `process`; падение при недоступном аудиоустройстве; «сирена» без
  затухания/голосов; отсутствие тестов процессора; поломка существующего
  демо/меню/геймплея; изменение файлов вне `examples/arena_demo.rs` без
  согласования.

## Не-цели
- Загрузка внешних WAV/музыки (используем собственный синтез; можно позже
  `AudioClipSource`), 3D-пространственный звук/Doppler в демо (опционально
  позже), микшер-UI/слайдер громкости (если просто — можно), изменение
  аудиодвижка (`audio*.rs`/`spatial.rs`) без необходимости.
