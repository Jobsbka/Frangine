# T-003 — Сериализация аудио-пресетов и сборка AudioGraph

Статус: done (принято 29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: субагент, приёмка — владелец.
Получено: 2026-12-29 23:20 GMT+3. Возвращено: 2026-12-29 23:27 GMT+3.
Длительность (факт): 7 мин.

## Результат
- `audio_graph.rs`:
  - `AudioStage` (Sine/WhiteNoise/Gain/Panner/Biquad/Spatial/Clip/Mixer),
    `AudioSourceStage` (Sine/WhiteNoise/Clip), `AudioMixerSource { stage, gain }`,
    `AudioPreset { spec, stages }`; вложенные микшеры запрещены.
  - `AudioPreset::to_json/from_json/from_file/to_file/build`: собственный
    строгий JSON, `schema_version: 1`, точные наборы полей, проверка типов,
    конечности и диапазонов, валидация spec/фильтров/поз/путей; `build()`
    загружает WAV в Clip только при сборке, применяет loop, вызывает prepare.
  - Новые варианты `AudioGraphError`: Spatial/Io/UnsupportedSchema/Serialization/
    Preset (существующие сохранены).
- Тесты: round-trip всех стадий и Biquad-фильтров, файловый round-trip,
  30+ негативных JSON-документов, сборка цепочек/клипа/микшера, проброс ошибок.
- Локально: `cargo test --lib audio_graph::` — 12 passed.
- Замечание: seed WhiteNoise сериализуется как f64 JSON, значения >2^53 могут
  терять точность; для типичных seed ок. Отмечено как известное ограничение.
