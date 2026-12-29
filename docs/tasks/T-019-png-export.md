# T-019 — Экспорт PNG и CLI export-texture

Статус: done локально (29.12.2026; полные гейты — в конце смены). P2.
Исполнитель: владелец.
Получено: 2026-12-29 23:29 GMT+3. Возвращено: 2026-12-29 23:29 GMT+3.
Длительность (факт): <1 мин (commit 23:28:47 → 23:29:51).

## Результат
- `image.rs`: `encode_png(&TextureAsset)`, `save_png(path, &TextureAsset)` —
  детерминированный RGBA8 PNG (заголовок IHDR, IDAT со stored DEFLATE-блоками
  по 65535 байт, CRC-32/Adler-32, IEND); тест round-trip с decode_png, включая
  несколько stored-блоков.
- `main.rs`: `export-texture <in.3tex> <out.png>`; CLI-тест импорт TGA →
  native .3tex → экспорт PNG → повторное декодирование совпадает.
- Локально: `cargo test --lib image::` — 9 passed; `--bin` — 6 passed.
