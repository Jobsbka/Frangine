# T-008 — Формат упаковки ассетов 3PAK

Статус: done локально (29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: владелец.
Получено: 2026-12-29 23:25 GMT+3. Возвращено: 2026-12-29 23:26 GMT+3. Длительность (факт): ~1 мин.

## Результат
- `pack.rs`: детерминированный версионированный архив `3PAK` v1 (magic, version,
  count, записи: name_len/kind/reserved/crc32/size/name/payload, сортировка по
  имени), CRC-32 проверка при чтении.
  - `PackWriter`: `add_blob`, `add_texture`, `add_mesh`, `build`, `write_to_file`,
    проверки пустых/длинных имён, дублей, лимитов (512 MiB, 65535 записей).
  - `PackReader`: `from_bytes`, `load_from_file`, `names`, `contains`, `kind`,
    `read_blob`, `read_texture`, `read_mesh`, типизированные ошибки.
- `lib.rs`: `pub mod pack;`.
- 4 unit-теста: детерминизм, typed round-trip, ошибки имён/нет записей/типа,
  порча/усечение/версия/хвост, файловая запись/загрузка.
- Локально: `cargo test --lib pack::` — 4 passed.
