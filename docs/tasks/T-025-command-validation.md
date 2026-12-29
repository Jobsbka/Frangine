# T-025 — Валидация команд CommandBuffer

Статус: done локально (29.12.2026; полные гейты — в конце смены). P2.
Исполнитель: владелец.
Получено: 2026-12-29 23:31 GMT+3. Возвращено: 2026-12-29 23:32 GMT+3.
Длительность (факт): <1 мин.

## Результат
- `render.rs`: `CommandBufferError::{NonFiniteMatrix, NonFiniteColor, InvalidDepth}`;
  `CommandBuffer::push` проверяет конечность матриц `SetCamera`/`DrawIndexed`,
  конечность цвета `Clear`, глубину `Clear` в 0..=1 (viewport >0 как раньше).
- Тест расширен: NaN-матрица camera/model, NaN цвет, depth 1.5 отклоняются без
  добавления команды.
- Локально: `cargo test --lib render::` — 4 passed.
