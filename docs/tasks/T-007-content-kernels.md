# T-007 — Контентные узлы графа: CheckerTexture, TextTexture, импорт в AssetNode

Статус: done локально (29.12.2026; полные гейты — в конце смены). P1.
Исполнитель: владелец.
Получено: 2026-12-29 23:25 GMT+3. Возвращено: 2026-12-29 23:26 GMT+3. Длительность (факт): ~1 мин.

## Результат
- `nodes.rs`:
  - `CheckerTexture` kernel (width/height/cellsX/cellsY, лимиты, legacy-паттерн
    клеток, возвращает `Value::Texture`) зарегистрирован в `register_core_kernels*`.
  - `TextTexture` kernel: `text`/`fontPath`/`fontSize`/`color` (0xRRGGBBAA),
    кэш шрифтов `BTreeMap<String, Arc<Font>>` под `Mutex`, рендер через
    `Font::render_text`, возвращает `Value::Texture`.
  - `AssetNode` расширен `assetType`: `"image"` (PNG/BMP/TGA через
    `AssetManager::load_texture_image`) и `"obj"` (OBJ через
    `AssetManager::load_mesh_obj`).
- `assets.rs`: публичные `TextureAsset::to_bytes/from_bytes` и
  `MeshAsset::to_bytes/from_bytes` (для pack/пайплайна).
- Тесты в `nodes.rs`: checker-паттерн, TextTexture с arial.ttf (если есть).
- Локально: `cargo test --lib nodes::` — 16 passed.

## Не-цели
- Полноценный UI-лейаут текста/мультистрочность, атласы.
