# T-021 — Процедурная текстура шума (NoiseTexture)

Статус: done локально (29.12.2026; полные гейты — в конце смены). P2.
Исполнитель: владелец.
Получено: 2026-12-29 23:30 GMT+3. Возвращено: 2026-12-29 23:30 GMT+3.
Длительность (факт): <1 мин (commit 23:29:51 → 23:30:33).

## Результат
- `nodes.rs`: `NoiseTexture` kernel (зарегистрирован в core kernels):
  детерминированный seeded value-noise + fBm (whitepoint-smoothstep
  интерполяция, `octaves` 1..8, `persistence` 0..1, `scale` в клетках на
  ширину), grayscale RGBA8, лимиты 4096 стороны/16M пикселей, проверка
  параметров; `Value::Texture(Arc<TextureAsset>)`.
- Тест: детерминизм, отличие seed, непостоянство паттерна, alpha=255, ошибка
  `octaves=99`.
- Локально: `cargo test --lib nodes::` — 17 passed.
