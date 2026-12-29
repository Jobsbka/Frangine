# T-026 — Исправление PNG dynamic Huffman + проверка на реальных PNG

Статус: done локально (29.12.2026; полные гейты — в конце смены). P0 bugfix.
Исполнитель: владелец.
Получено: 2026-12-29 23:32 GMT+3. Возвращено: 2026-12-29 23:32 GMT+3.
Длительность (факт): <1 мин.

## Проблема
Проверка на реальных PNG из `gres/.../json-src/docs` показала отказ
`invalid image data` для всех 8-битных non-interlaced изображений (color types
2/4/6). Причина: в `Huffman::new` при вычислении канонических кодов для
`bits=1` ошибочно учитывался `counts[0]` (число неиспользуемых символов) —
fixed-Huffman тест проходил (там counts[0]=0), а dynamic Huffman ломался.

## Исправление
- `image.rs`: для `bits == 1` предыдущий счётчик = 0; добавлен регрессионный
  тест `decodes_png_with_dynamic_huffman_deflate` (4x4 RGBA, zlib level 9
  dynamic block, эталонные пиксели).
- Ручная проверка реальных PNG: `avatars.png` 256x5056, `icon.png` 16x16,
  `icon@2x.png` 32x32, `callback_events.png`, `ios.png` 750x1334,
  `macos.png` 1714x1492 — успешно импортированы CLI `import-texture`.
- `json_syntax_number.png` — 4-bit indexed palette: явно `UnsupportedFormat`
  (поддержка low bit depth — отдельная задача).
- Локально: `cargo test --lib image::` — 10 passed.
