# T-001 — Аудио IO-процессоры

Статус: done (принято 29.12.2026). Приоритет P0. Исполнитель: субагент, приёмка — владелец.
Получено: 2026-12-29 23:20 GMT+3. Возвращено: 2026-12-29 23:22 GMT+3. Длительность (факт): ~2 мин.

## Цель
Дополнить `audio_graph` стадиями, необходимыми для полноценного звукового
пайплайна, в стиле легаси `soundn/io_nodes`, сохранив real-time контракт.

## Текущее состояние
- `audio_graph.rs`: `AudioGraph` умеет цепочку `AudioProcessor`, оффлайн-рендер.
- `audio_nodes.rs`: `SineOscillator`, `WhiteNoise`, `Gain`, `Panner`,
  `BiquadProcessor`.
- `audio_asset.rs`: WAV import (PCM16/float32) / export.
- Нет процессора-источника из WAV-клипа, нет микшера нескольких буферов в
  реальном времени, нет записи/мониторинга в процессе.

## Задачи (предложение)
1. `AudioClip`/`WavSource` как `AudioProcessor`: на `prepare` загружается и
   валидируется WAV (или принимается готовый `AudioAsset`), конвертация
   каналов/частоты не должна аллоцировать в `process`; поддержка loop и
   позиционирования без аллокаций.
2. `MixerProcessor`: суммирование нескольких заранее подготовленных источников
   в выходной буфер с клиппингом/или без, без аллокаций в `process`.
3. Документация/тесты: детерминированные тесты на sample-exact вывод, loop,
   позиционирование, несовпадение spec, переполнение.
4. Обновить `CHANGELOG.md`, `README.md`, `RUST_MIGRATION.md`.

## Не-цели
- Не менять core Graph/runtime и не встраивать аудио в core Graph (отдельная
  задача T-002).
- Не добавлять crate-зависимости.
- Не менять платформенные адаптеры без необходимости.

## Инварианты
- Zero-deps, MSRV 1.70, `unsafe` запрещён в этих модулях.
- `process` без аллокаций/локов/паник; ошибки — типизированные enum.
- Валидация NaN/Inf/размеров на этапе `prepare`/конструктора.

## Критерии приёмки
- `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`,
  `cargo test --all-targets` — зелёные.
- Unit-тесты покрывают успешные и ошибочные сценарии.
- Публичные API документированы; обновлены CHANGELOG/README/RUST_MIGRATION.

## Результат приёмки
- `audio_nodes.rs`: `AudioClipSource` (`new`/`from_asset`/`from_wav`, prepare-time
  конвертация каналов 1↔2 и линейный ресемплинг, loop/seek/reset, конец → нули,
  без аллокаций в `process`), `MixerProcessor` (источники + гейны, preallocated
  scratch, `prepare` атомарен, `process` без аллокаций; блок ограничен
  `block_size`), `AudioNodeError::Asset`.
- 8 новых unit-тестов (10 в audio_nodes::tests); `cargo test --all-targets` —
  109 lib + 3 CLI passed; `cargo +1.70.0 check --all-targets` — pass.
- Владелец принял после личного прогона fmt/clippy/test/headless-smoke и
  просмотра diff; commit вместе с T-004.
