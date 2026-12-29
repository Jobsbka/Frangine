# T-016 — Мостик core Graph → AudioGraph

Статус: done локально (29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: владелец.
Получено: 2026-12-29 23:28 GMT+3. Возвращено: 2026-12-29 23:28 GMT+3.
Длительность (факт): <1 мин (до 23:28:47 по коммиту).

## Результат
- `audio_bridge.rs` (ADR-007):
  - `build_audio_graph(graph: &Graph, root: NodeId, spec: AudioSpec) -> Result<AudioGraph, AudioBridgeError>`.
  - Узлы core Graph с портом типа `"audio"`: `AudioSine`, `AudioWhiteNoise`,
    `AudioClip`, `AudioGain`, `AudioPanner`, `AudioBiquad`, `AudioSpatial`
    (имена с префиксом `Audio`, чтобы не конфликтовать с числовыми Gain и т.п.).
  - Сбор линейной цепочки от root вверх до единственного источника, валидация
    портов/линейности/параметров (finite, типы, диапазоны, WAV path, boolean
    looping, vec3-позиции/ориентация пары, строковые фильтры Biquad),
    `AudioPreset`-совместимые значения; `AudioGraph::prepare()` внутри.
  - Типизированные ошибки `AudioBridgeError` с `From<GraphError/AudioGraphError/
    AudioNodeError/SpatialError>`.
- Тесты: сравнение цепочки Sine→Gain→Biquad с ручным `AudioGraph` sample-exact;
  Clip (WAV temp, loop) + Spatial energy pan; WhiteNoise/Panner; ошибки
  (неподдерживаемый узел, порты, нелинейность, отсутствующий path/gain/поза,
  pan на mono, неизвестный root).
- Локально: `cargo test --lib audio_bridge::` — 4 passed.
