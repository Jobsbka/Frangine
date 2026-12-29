# T-027 — PNG цветовые типы 1/2/4 бит (palette/gray)

Статус: done локально (29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: владелец.
Получено: 2026-12-29 23:32 GMT+3. Возвращено: 2026-12-29 23:33 GMT+3.
Длительность (факт): ~1 мин.

## Результат
- `image.rs`:
  - `PngHeader` хранит `bit_depth`; поддержаны color type 0/3 с bit depth
    1/2/4/8 (и 8-bit для 2/4/6), 16-bit/interlace по-прежнему явно
    `UnsupportedFormat`.
  - `row_bytes`/`filter_bpp` считаются по bits_per_pixel (PNG-фильтры для
    sub-byte пикселей), `expand_png` распаковывает packed samples, масштабирует
    grayscale (1→0/255, 2→*85, 4→*17), поддерживает PLTE/tRNS с индексами.
  - Тесты: 4-bit indexed с tRNS (3 пикселя), 1-bit gray (4 пикселя), 2-bit
    gray (2 пикселя).
- Реальный PNG `gres/.../json_syntax_number.png` (1836x2055, 4-bit palette)
  успешно импортирован через CLI `import-texture`.
- Локально: `cargo test --lib image::` — 11 passed.
