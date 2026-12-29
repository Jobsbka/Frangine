# T-023 — Атлас глифов шрифта (FontAtlas)

Статус: done локально (29.12.2026; полные гейты — в конце смены). P2.
Исполнитель: владелец.
Получено: 2026-12-29 23:30 GMT+3. Возвращено: 2026-12-29 23:31 GMT+3.
Длительность (факт): <1 мин (23:30:33 → 23:31:21).

## Результат
- `font.rs`: `AtlasGlyph { ch, x, y, width, height, left, top, advance }`,
  `FontAtlas { font_size, width, height, glyphs: BTreeMap<char, AtlasGlyph>, texture }`,
  `Font::build_atlas(font_size, chars, max_width)` — детерминированная
  shelf-упаковка (сортировка по Unicode, отступ 1px, пустые глифы с метриками,
  RGBA8 с белым RGB и coverage в alpha), лимиты 4096/16M пикселей, ошибки
  `FontError::InvalidSize/MissingGlyph`.
- Тест с `arial.ttf`: детерминизм, 9 уникальных глифов для "Hello World!",
  границыUV, непустые пиксели, ошибки размера/ширины.
- Локально: `cargo test --lib font::` — 4 passed.
