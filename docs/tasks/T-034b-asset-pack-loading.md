# T-034b — AssetManager: монтирование 3PAK и загрузка ассетов из паков

Статус: done (принято 30.12.2026 после ревью; полные гейты — в конце смены).
Получено: 2026-12-30 13:19 GMT+3. Возвращено: 2026-12-30 13:20 GMT+3.
Длительность (факт): 1 мин.

## Результат приёмки
- `assets.rs`: `AssetError::Pack(PackError)` (+Display/From/source),
  `PackEntryInfo { name, kind, size }`, `MAX_MOUNTED_PACKS=64`;
  `AssetManager.packs: RwLock<BTreeMap<PathBuf, Arc<PackReader>>>`,
  внутренний `AssetKey::{File(PathBuf), Pack{pack,entry}}` (file/pack
  пространства ключей разделены типом, конфликт с `resolve_path` невозможен);
  API `mount_pack` (resolve+canonical, load_from_file, повторное монтирование
  заменяет и вытесняет старые pack-кэши, лимит 64 -> SizeLimit, ошибки без
  мутаций), `unmount_pack` (false если не смонтирован, всегда вытесняет
  кэш-ключи пака), `mounted_packs` (BTreeMap-порядок), `pack_entries`
  (sorted, try_reserve), `load_pack_texture`/`load_pack_mesh` (авто-монтирование
  по пути, кэш с тем же `Arc`, ошибки не оставляют записей).
- `clear_cache` чистит только textures/meshes (паки остаются); `clear`
  чистит кэши, search paths и packs; `texture_count`/`mesh_count`/`cache_len`
  учитывают pack-ассеты; `evict_texture`/`evict_mesh` работают только с
  File-ключами и паки не трогают; unit-порядок блокировок packs -> textures ->
  meshes -> search_paths, при PoisonedLock мутаций нет.
- `pack.rs`: `PackError::Asset(Box<AssetError>)` (вынужденно против
  рекурсивного размера enum) + `Error::source()` для Io/Asset; `From<
  AssetError>` обновлён; существующие тесты/CLI зелёные.
- 6 новых тестов `assets::` (31 всего): mount/count/entries (blob/mesh с
  нормалями и без/texture, сортировка/kind/size), загрузка/сверка данных/
  Arc::ptr_eq/счётчики/clear_cache+перезагрузка, авто-монтирование, ошибки
  (отсутствующий/битый/обрезанный/CRC/EntryNotFound/пустое имя/WrongKind) без
  монтирования, unmount+вытеснение+авто-ремонт, замена пака+вытеснение, clear,
  лимит 64 и замена на лимите, Display/From/source/Box-Asset, Send+Sync;
  `cargo test --lib` — 619 passed; `cargo clippy --lib --tests -- -D warnings`
  — 0 ошибок.
- Риски/замечания: публичный вариант `PackError::Asset` стал boxed
  (`Box<AssetError>`) — вне крейта никто не конструирует, но это изменение
  API; `load_from_file` читает весь пак в память (лимит 64 × MAX_PACK_BYTES);
  гонка unmount vs параллельная загрузка того же пака теоретически может
  оставить запись в кэше (межоперационная блокировка не удерживается;
  отдельные операции атомарны).
Основание: закрытие остатка T-034 (`docs/TASKS.md`: «загрузка 3PAK в
AssetManager/манифест остаётся»), `pack.rs` (`PackReader`/`PackKind`/
`PackError`, `read_texture`/`read_mesh`/`names`/`kind`/`size`),
`assets.rs` (`AssetManager` с RwLock-кэшами текстур/мешей, search paths,
`load_*_auto`, `clear_cache`/`clear`). Зависит от T-012/T-034 (done).

## Цель
Научить `AssetManager` монтировать упаковки `3PAK` и загружать из них
текстуры/меши с тем же кэшированием/потокобезопасностью/типизированными
ошибками, что и файловые ассеты; без изменения формата `3PAK` и без
сторонних зависимостей.

## Объём (файлы: `3tone/rust/src/assets.rs`, при необходимости минимально
`3tone/rust/src/pack.rs`; другие файлы не трогать)
1. `assets.rs`:
   - `AssetError`: добавить `Pack(PackError)` (Display: `"asset pack error:
     {e}"`, `From<PackError>`, при необходимости `source()`? — проверь
     текущий `Error` impl: сейчас `impl Error for AssetError {}`; можно
     добавить `source()` для Pack/Image/Ga/Io, не ломая Display/Debug).
   - `AssetManager` поле `packs: RwLock<BTreeMap<PathBuf, Arc<PackReader>>>`
     (или аналогичное; `PackReader` уже Send+Sync? проверь — если нет,
     хранить разобранные данные/блокировку; не ломать `Default`).
   - API (имена/сигнатуры уточни, но контракт сохрани; все пути через
     `resolve_path` + канонизация, ошибки типизированы, ошибки не оставляют
     частичного состояния):
     * `mount_pack(&self, path: impl AsRef<Path>) -> Result<usize, AssetError>`:
       найти файл (resolve_path; если путь абсолютный/существует — напрямую),
       прочитать `PackReader::load_from_file` (ошибки -> Pack), сохранить в
       `packs` по каноническому пути (повторное монтирование того же пути
       заменяет/перечитывает; вернуть число записей). Проверить лимит
       количества паков? (например, не более 64; иначе `AssetError::SizeLimit`
       или новый вариант) — политика/лимит с doc.
     * `unmount_pack(&self, path: impl AsRef<Path>) -> Result<bool, AssetError>`:
       удалить пак из `packs` (false если не был смонтирован) и вытеснить
       закэшированные ассеты этого пака (см. ключи кэша ниже) из textures/
       meshes; ошибки lock -> `PoisonedLock`.
     * `mounted_packs(&self) -> Result<Vec<PathBuf>, AssetError>` (отсортировано
       детерминированно).
     * `pack_entries(&self, pack_path: impl AsRef<Path>) -> Result<Vec<PackEntryInfo>, AssetError>`
       где `PackEntryInfo { name: String, kind: PackKind, size: usize }`
       (Clone/Debug/PartialEq; sorted by name; `PackKind` уже Clone/Copy/Eq);
       если пак не смонтирован — автоматически смонтировать или вернуть
       `UnknownPack`? предпочтительно авто-монтирование по пути (как
       остальные load_*), либо явная ошибка; задокументируй.
     * `load_pack_texture(&self, pack_path: impl AsRef<Path>, entry: &str) ->
       Result<Arc<TextureAsset>, AssetError>`: пак должен быть смонтирован или
       авто-монтируется; `PackReader::read_texture(entry)` (WrongKind/
       EntryNotFound/Asset ошибки маппятся через Pack); кэшировать в
       `textures` под синтетическим ключом, однозначно кодирующим (canonical
       pack path, entry), например `PathBuf::from(format!("3pak://{}#{}",
       pack.display(), entry))` (не должно конфликтовать с реальными
       файловыми путями; проверь, что `resolve_path` не путает); повторная
       загрузка возвращает тот же `Arc`; `load_pack_mesh` аналогично
       (`read_mesh`, кэш `meshes`); ошибка загрузки не оставляет мусора в
       кэше.
     * опционально `load_texture_auto`/`load_mesh_auto` поддержка `3pak://`
       URI? — не обязательно; если просто, можно `load_pack_texture`/
       `load_pack_mesh`; не ломать существующие auto-load/format sniffing
       (`.3tex/.3msh/.png/.bmp/.tga/.obj`).
     * `clear_cache`/`clear`: `clear_cache` очищает кэши текстур/мешей (как
       сейчас; паки остаются смонтированными? — да, задокументируй);
       `clear` очищает кэши, search paths и **packs** (или отдельно
       задокументируй; предпочтительно все).
     * `cache_len`/`texture_count`/`mesh_count` учитывают закэшированные
       ассеты из паков; `evict_texture`/`evict_mesh` с синтетическим ключом
       не обязаны, но файловые evict не должны ломать паки.
2. **Тесты** (`assets.rs`; временные файлы только в `std::env::temp_dir()` с
   уникальными именами (pid/счётчик) и обязательной очисткой; либо
   `PackWriter` + `write_to_file` в temp):
   - собрать `3PAK` с текстурой, мешем (с нормалями и без) и blob;
     `mount_pack` -> count; `mounted_packs`; `pack_entries` (sorted/kind/size);
     `load_pack_texture`/`load_pack_mesh` возвращают корректные данные
     (сравнить с исходными), кэш переиспользует `Arc` (Arc::ptr_eq),
     `texture_count`/`mesh_count`/`cache_len` учитывают; повторная загрузка
     после `clear_cache` перечитывает из смонтированного пака;
   - ошибки: несуществующий pack -> ошибка; битый pack (мусор/обрезка) ->
     `AssetError::Pack(...)` без монтирования; отсутствующая запись ->
     EntryNotFound; неверный kind (texture entry как mesh) -> WrongKind;
     `unmount_pack` -> false/true, кэш вытеснен (повторная загрузка
     авто-монтирует или ошибка по политике); `clear` очищает packs;
   - авто-монтирование по пути `load_pack_texture` без mount (если
     реализовано) и лимит паков; lock poisoning не тестировать отдельно;
   - `Display`/`From<PackError>`; существующие тесты assets/pack/CLI зелёные;
     `cargo test --lib assets::`, `cargo test --lib`, `cargo check`,
     `cargo clippy --lib --tests -- -D warnings` — 0 ошибок; без
     `unsafe`/`#[allow]`/`unwrap()`/`panic!` в библиотечном коде.
3. **Оформление**: doc-комментарии на английском; контракт синтетических
   ключей кэша, авто-монтирования/лимитов, unmount/clear, потокобезопасности
   — в doc-комментариях/модуле. MSRV 1.70. Локально: rustfmt изменённых
   файлов, тесты, check, clippy. Полные гейты не запускай. Отчёт по Agents.md
   с временем, соглашениями и рисками.

## Признаки игрушечной реализации (не принимать)
- Заглушки, `TODO`, `unwrap()`/`expect()`/`panic!` в библиотечном коде,
  `#[allow]`/`unsafe`/новые зависимости, изменение файлов вне `assets.rs`/
  `pack.rs`.
- Загрузка без реального `PackReader`/кэша (каждый раз новый `Arc`),
  смешение синтетических ключей с реальными путями/конфликты, частичные
  мутации при ошибках, паника/утечка temp-файлов в тестах, поломка
  существующих file-based load/auto/evict/clear.
- Тесты только на happy path; нет проверок ошибок/kind/mount/unmount/cache/
  temp-очистки.

## Не-цели
- Сжатие 3PAK (T-039), манифест зависимостей/пересборка, потоковая загрузка,
  CLI-команды mount/list (при желании отдельно); изменение формата `3PAK`.
