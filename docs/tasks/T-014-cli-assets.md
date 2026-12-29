# T-014 — CLI команды импорта и упаковки ассетов

Статус: done локально (29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: владелец.
Получено: 2026-12-29 23:27 GMT+3. Возвращено: 2026-12-29 23:28 GMT+3.
Длительность (факт): ~1 мин.

## Результат
- `main.rs`:
  - `import-texture <image> <out.3tex>` — PNG/BMP/TGA → `TextureAsset` →
    нативный формат.
  - `import-mesh <mesh.obj> <out.3msh>` — OBJ → `MeshAsset` → нативный формат.
  - `pack <out.3pak> [name=path ...]` — упаковка с определением типа по
    расширению (png/bmp/tga → texture, obj → mesh, остальное → blob).
  - `inspect-pack <pack.3pak>` — список записей (имя, тип, размер).
- `pack.rs`: `PackReader::size`.
- 2 новых CLI-теста (временные файлы, удаление после): импорт текстуры/меша,
  упаковка/инспекция/ошибка аргумента.
- Локально: `cargo test --bin threetone` — 5 passed, `pack::` — 4 passed.
