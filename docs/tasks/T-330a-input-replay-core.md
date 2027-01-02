# T-330a — QA-001a: детерминированный Replay/Record ввода (core)

Контекст: по `docs/ROLES_CJM_GAPS.md` (T-330 P1) нет QA-инструментария
записи/воспроизведения ввода и регрессий. Нужен production core в новом
модуле `replay.rs` (zero-deps, детерминизм, лимиты, typed-ошибки, OGON),
поверх существующих `input.rs` типов ввода.

## Файлы (только эти)
- `3tone/rust/src/replay.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod replay;`)
Без правок других rust/src (ga_dcc.rs занят T-338b1; locale.rs — T-327a),
editor, docs, git.

## Задача
1. Внимательно изучить `input.rs` (`InputState`, `InputSnapshot`,
   `InputEvent`, коды клавиш/мыши/колесо/курсор/символы и т.п.):
   - `ReplayFrame { dt_seconds: f32 (finite, 0..=limit), inputs: Vec<
     ReplayInput> или InputSnapshot/события, size? }`; `ReplayInput` —
     сериализуемые типизированные события/состояние, достаточные для
     детерминированного воспроизведения (cursor/mouse/keys/char/wheel/
     gamepad если есть в input.rs); конвертация `from_input_event`/
     `to_input_event` или `ReplayFrame::from_snapshot(dt, &InputSnapshot)`;
   - `ReplayRecording { version, frames: Vec<ReplayFrame>, metadata? }`:
     `record_frame(dt, &InputSnapshot)` с лимитами (кадры/события/размер/
     длительность/размеры окна), `Replayer`/`Playback`:
     `advance(dt) -> Result<Option<ReplayFrame/InputSnapshot>, ReplayError>`
     / `next_frame` / `seek(frame_index)` / `reset` / `progress`;
     детерминированный порядок; ошибки `ReplayError` (`Display`/`Error`:
     InvalidVersion/InvalidFrame/LimitExceeded/NonFinite/InvalidInput/
     UnexpectedEof/Ogon/JsonNotAllowed/...).
   - OGON-кодек: `ReplayRecording::to_ogon_string/from_ogon_str` (строгий
     `crate::ogon`, `format "3tone.qa.replay"`, `schema "1"`, canonical/
     deterministic, round-trip полный; JSON отвергается; отказы на
     unknown/missing/битые значения/NaN/лимиты/дубликаты). Альтернативный
     компактный бинарный формат не обязателен; OGON — основной.
   - Опционально hash/checksum записи (`determinism_hash`/FNV-1a64) и
     сравнение двух записей/воспроизведений (`verify_playback`).
   - Тесты: запись 1..N кадров с разными событиями (курсор/клик/клавиши/
     символ/колесо), round-trip OGON (canonical/determinism), playback
     выдаёт те же события/кадры и прогресс, seek/reset/пустая запись,
     отказы (JSON/битый OGON/неизвестная схема/неизвестный тип события/
     NaN dt/отрицательный dt/лимиты кадров/событий/размера строк), ошибки
     не оставляют частичных мутаций; конвертация InputEvent↔ReplayInput
     round-trip для всех поддерживаемых вариантов (неподдерживаемые —
     typed ошибка или явно задокументированы). Без unwrap/expect/panic/
     TODO/новых allow; zero-deps; MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib replay::`, `cargo check`, `rustfmt
   --edition 2021 src\replay.rs src\lib.rs`, clippy по своим файлам при
   возможности; полные гейты не запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски/что не покрыто. Без коммитов/push.
