# T-022 — Валидация и запись RenderScene в CommandBuffer

Статус: done локально (29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: владелец.
Получено: 2026-12-29 23:30 GMT+3. Возвращено: 2026-12-29 23:31 GMT+3.
Длительность (факт): <1 мин (23:30:33 → 23:31:21).

## Результат
- `render.rs`:
  - `RenderSceneError { NonFiniteTransform, UnknownMesh, InvalidClearColor,
    InvalidDepth, CommandBuffer }` (+ Display/Error/From).
  - `RenderScene::validate()` — проверка конечности всех transforms.
  - `RenderScene::record(buffer, camera, clear_color, depth, index_count)` —
    валидирует цвет/глубину/сцену/наличие index_count для всех мешей до начала
    записи, затем пишет `SetCamera`, `Clear`, `DrawIndexed` и закрывает буфер
    (транзакционно: при ошибке буфер не изменяется).
- Тест: запись 2 draw-команд (4 команды всего), порядок, ошибки NaN transform,
  неизвестный mesh, depth вне 0..1, NaN цвет; буфер остаётся пустым при ошибках.
- Локально: `cargo test --lib render::` — 4 passed.
