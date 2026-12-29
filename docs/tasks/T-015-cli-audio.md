# T-015 — CLI команды аудио-пресетов

Статус: done локально (29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: владелец.
Получено: 2026-12-29 23:27 GMT+3. Возвращено: 2026-12-29 23:28 GMT+3.
Длительность (факт): <1 мин (commit 23:27:43 → 23:28:47).

## Результат
- `main.rs`: `render-audio <preset.json> <out.wav> <seconds>` (загрузка
  `AudioPreset`, `build()`, `render_to_wav`) и `validate-audio-preset <file>`
  (проверка JSON/сборки/подготовки, вывод spec и числа стадий).
- Тест `renders_and_validates_audio_presets_through_cli`: временные файлы,
  80 кадров WAV 8 кГц за 0.01с, ошибка неверной длительности.
- Локально: `cargo test --bin threetone` — 6 passed.
