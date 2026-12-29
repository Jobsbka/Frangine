# T-034 — AssetManager: search paths, unified import, cache management

Статус: done (принято 29.12.2026 после ревью/локальных тестов; полные гейты —
в конце смены). P2.
Получено: 2026-12-29 23:35 GMT+3. Возвращено: 2026-12-29 23:37 GMT+3.
Длительность (факт): 2 мин.

## Результат приёмки
- `assets.rs`: search paths (`add_search_path/clear_search_paths/search_paths/
  resolve_path`), `InvalidSearchPath`, auto-загрузчики `load_texture_auto`/
  `load_mesh_auto` (native/image/OBJ + магия), общий канонический кэш и
  перепроверка под write-lock, исправлен ключ кэша при `save_*` после записи,
  `clear_cache`/`texture_count`/`mesh_count`/`cache_len`/`evict_texture`/
  `evict_mesh`; 18 тестов assets (всего 168 lib-тестов по отчёту).
- Владелец: diff просмотрен, локальный `cargo test --lib assets::` — 18 passed.
Идея из ArxCore `AssetManagerAC` (search paths/loaders/cache) и нашего
`assets.rs` (нативные форматы + image/OBJ импорт).

## Цель
Сделать работу с ассетами предсказуемой для игры/тулинга: поиск файлов по
search paths, единая загрузка по расширению/сигнатуре, управление кэшем и
диагностика — без сторонних зависимостей.

## Текущее состояние
- `assets.rs`: `AssetManager` с двумя `RwLock<BTreeMap<PathBuf, Arc<...>>>`
  (textures/meshes), `load_texture`/`load_mesh` (только нативные форматы),
  `load_texture_image` (PNG/BMP/TGA), `load_mesh_obj` (OBJ), `save_texture`,
  `save_mesh`, `clear`; ключи — canonicalized пути.
- Нет search paths, нет `clear_cache`/`cache_len`/статистики, нет единой
  загрузки «определи формат по файлу», нет загрузки из `3PAK` в AssetManager.

## Объём (production-grade)
1. **Search paths** в `AssetManager`:
   - `add_search_path(&self, path) -> Result<(), AssetError>` (каталог должен
     существовать/быть директорией; canonicalize; дубликаты игнорировать;
     порядок сохранять), `clear_search_paths`, `search_paths() -> Vec<PathBuf>`,
     `resolve_path(&self, path: impl AsRef<Path>) -> Option<PathBuf>`:
     если путь абсолютный/существует — вернуть его; иначе пробовать по порядку
     `search_path.join(path)`, вернуть первый существующий файл (canonical).
     Потокобезопасность как у остальных полей (`RwLock`), ошибки
     `PoisonedLock`.
2. **Единая загрузка**:
   - `load_texture_auto(&self, path) -> Result<Arc<TextureAsset>, AssetError>`:
     разрешает путь через `resolve_path`, определяет формат по расширению
     (`.png/.bmp/.tga` → image, иначе native) или по магии (native `3TEX`,
     PNG/BMP), кэширует под canonical-путём в общем кэше (не дублировать
     загрузку одного файла разными методами; если файл уже в кэше — вернуть
     тот же `Arc`).
   - `load_mesh_auto(&self, path) -> Result<Arc<MeshAsset>, AssetError>`:
     `.obj` → OBJ, иначе native; аналогично кэш/`resolve_path`.
   - Существующие `load_texture`/`load_mesh`/`load_texture_image`/`load_mesh_obj`
     сохранить совместимыми; они должны использовать `resolve_path` так, чтобы
     search paths работали и для них (и не ломать текущие тесты).
3. **Кэш/диагностика**:
   - `clear_cache(&self)` (оба кэша), `cache_len(&self) -> Result<usize, AssetError>`
     или два метода `texture_count`/`mesh_count` (выбери чистое API и
     задокументируй), `evict_texture(&self, path)`/`evict_mesh` по желанию.
4. **Ошибки**: использовать/расширить `AssetError` типизированно
   (`NotFound`/`InvalidSearchPath` или понятные существующие варианты), не
   паниковать на несуществующих/недоступных путях/каталогах.
5. Тесты в `assets.rs` (временные файлы/каталоги в `std::env::temp_dir()` с
   уникальными именами, очистка):
   - search path разрешает относительный путь, приоритет порядка, абсолютный
     путь, несуществующий путь -> None/ошибка;
   - duplicate search path, добавление файла вместо каталога -> ошибка;
   - `load_texture_auto` для native `.3tex`, PNG/BMP/TGA, неверного формата ->
     понятная ошибка; повторная загрузка возвращает тот же `Arc` (общий кэш);
   - `load_mesh_auto` для native `.3msh` и `.obj`; ошибки;
   - `clear_cache`/счётчики; изоляция texture/mesh кэшей как в существующем
     save_texture/save_mesh.

## Не-цели
- Реестр подключаемых загрузчиков/плагинов (отдельная задача T-038) и
  манифест пакетов — пока не нужны.
- Менять бинарные форматы текстур/мешей.

## Критерии приёмки
- Нет регрессий существующих тестов assets/image/nodes/baking.
- Локально: `rustfmt --edition 2021 rust/src/assets.rs`,
  `cargo test --lib assets::`, `cargo check`.
- Владелец: строгое ревью (нет игрушечных веток, гонок, паник на путях),
  полные гейты в конце смены.
