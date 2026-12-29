# T-004 — Декодер изображений (PNG/BMP/TGA) → TextureAsset

Статус: done (принято 29.12.2026). Приоритет P1. Исполнитель: владелец.

## Цель
Добавить собственный zero-dependency импорт растровых изображений в
`TextureAsset` (RGBA8), чтобы использовать реальные текстуры/UI без
сторонних crate.

## Объём
- `3tone/rust/src/image.rs`:
  - PNG: строгий парсер чанков (IHDR/PLTE/tRNS/IDAT/IEND), проверка CRC-32,
    собственный zlib/INFLATE (stored/fixed/dynamic Huffman), Adler-32,
    PNG-фильтры 0..4, Paeth, 8-бит цветовые типы 0/2/3/4/6, non-interlaced;
    явный отказ для 16-бит/interlaced/неизвестных вариантов.
  - BMP: 24/32-bit BI_RGB, bottom-up/top-down, выравнивание строк.
  - TGA: uncompressed/RLE true-color 24/32-bit и grayscale 8-bit, ориентации
    top/bottom/left/right.
  - `decode_png`, `decode_bmp`, `decode_tga`, `decode_image`, `load_image`.
  - Лимиты размеров/входа, типизированные ошибки `ImageError`.
- `assets.rs`: `AssetError::Image`, `AssetManager::load_texture_image`.
- `lib.rs`: экспорт `pub mod image;`.
- Тесты: PNG (filters, palette/tRNS, gray/alpha/RGB, fixed Huffman, ошибки),
  BMP (padding, ориентация), TGA (RLE/origins), sniff/load/AssetManager.

## Не-цели
- Кодирование PNG, запись внешних форматов, интерлированных PNG, 16-бит.
- Изменение формата `TextureAsset` (он остаётся RGBA8).

## Критерии приёмки
- Все существующие + новые тесты зелёные, clippy pedantic без предупреждений,
  fmt --check, MSRV 1.70.
- Нет паник на усечённых/повреждённых данных (только `Result`).
- Документация/CHANGELOG обновлены.

## Результат приёмки
- `image.rs`: PNG (8-бит, color types 0/2/3/4/6, PLTE/tRNS, фильтры 0-4,
  собственный INFLATE stored/fixed/dynamic + CRC-32/Adler-32, отказ 16-бит и
  interlace), BMP 24/32-bit, TGA 2/10/3/11 с ориентациями; `decode_image`/
  `load_image`; 8 unit-тестов.
- `assets.rs`: `AssetError::Image`, `AssetManager::load_texture_image` (кэш).
- Гейты: fmt --check pass, clippy --all-targets -D warnings pass,
  test --all-targets 109 lib + 3 CLI pass, `+1.70.0 check --all-targets` pass,
  headless-smoke/no-audio pass.
