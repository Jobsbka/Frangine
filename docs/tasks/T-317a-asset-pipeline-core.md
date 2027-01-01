# T-317a — ASSET-PIPE-001a: ядро пайплайна ассетов (manifest/зависимости/импорт)

Контекст: по `docs/ROLES_CJM_GAPS.md` (T-317 P0) нет продуктового пайплайна
ассетов: импорт только CLI, нет manifest/зависимостей/авто-реимпорта/
ассет-браузера. UI-слой будет отдельным инкрементом (T-317b в editor), а
сейчас нужно production-ядро в новом модуле без дублирования `assets.rs`/
`pack.rs`/`ogon.rs`/`native_asset.rs`.

## Файлы (только эти)
- `3tone/rust/src/asset_pipeline.rs` (новый)
- `3tone/rust/src/lib.rs` (только `pub mod asset_pipeline;`)
Без правок editor, других rust/src, docs, git. (T-302c работает в
editor/model.rs/ui_dock.rs — не пересекается.)

## Задача
1. `asset_pipeline.rs`:
   - Типы: `AssetKind` (Mesh/Texture/Audio/Material/Shader/Scenario/Scene/
     Other — по расширению/явно), `AssetId` (стабильная строка/слаг или
     числовой id с валидацией), `AssetEntry` (id, kind, relative path под
     `assets/`, size, deterministic content hash — e.g. FNV-1a 64/128 без
     новых зависимостей, dependencies: Vec<AssetId>, imported_from:
     Option<String>, version/формат), `AssetManifest` (entries, version,
     project id/name), `AssetPipelineError` (typed: Display/Error RU/EN или
     RU как в редакторе; I/O с путём, InvalidPath/PathEscape, NotUtf8,
     TooLarge(limit), DuplicateId, MissingDependency, Cycle,
     UnsupportedFormat, InvalidOgon, LimitExceeded...).
   - Безопасная работа с путями: только относительные нормализованные пути
     внутри корня (`assets/...`), отказ `..`/абсолютным/пустым/backslash
     escape/длинным (>лимит) путям; лимит глубины/числа файлов/размера
     файла; UTF-8 имена; детерминированный порядок обхода (BTreeMap/
     сортировка).
   - `scan_assets(root) -> AssetManifest`: обходит `<root>/assets`,
     классифицирует по расширению (`.fbx/.obj/.native.ogon/.png/.bmp/.tga/
     .wav/.material.ogon/.scenario.ogon/.ogon/...`), считает hash/size,
     строит id из относительного пути (валидирует коллизии), stable
     deterministic manifest; ошибки I/O/лимитов типизированы.
   - `validate_manifest(&manifest)`: уникальность id, зависимости
     существуют, нет циклов (детерминированный DFS/Kahn), пути безопасны,
     лимиты; отчёт/ошибка.
   - `import_asset(source, project_root, kind_hint) -> AssetEntry/AssetImport`:
     копирование в `assets/...` с проверкой размера/расширения/пути,
     атомарная запись (temp+rename в temp? в пределах temp/проекта с
     cleanup при ошибке), отказ при коллизии без перезаписи (или явный
     флаг overwrite в отдельной функции), hash/entry возвращаются,
     manifest может быть обновлён транзакционно (ошибка не оставляет
     частичных файлов/manifest).
   - OGON-кодек `AssetManifest::to_ogon_string/from_ogon_str`: строгий
     `crate::ogon`, `format "3tone.asset.manifest"`, `schema "1"`, canonical/
     deterministic, round-trip полный, отказы на JSON/неизвестный формат/
     schema/битые ссылки/дубликаты/NaN/лимиты; без JSON-зависимости.
   - `reimport_plan(&manifest, root)`: по content hash определяет changed/
     missing/added (без mtime для детерминизма), возвращает детерминированный
     план/ошибки.
   - Тесты (с созданием/очисткой временных директорий в `std::env::temp_dir`
     с уникальным именем процесса/теста, cleanup даже при ошибках):
     scan/import/reimport round-trip, детерминизм manifest/hash/порядка,
     OGON round-trip/canonical/отказы, path escape/absolute/`..`/битые
     имена, лимиты размера/числа/глубины, дубликаты id, missing/cycle
     dependencies, collision import без перезаписи, атомарность при ошибке,
     не-UTF8/отсутствующий файл, JSON reject. Без unwrap/expect/panic в
     библиотечном коде.
2. Проверки: `cargo test --lib asset_pipeline::`, `cargo test --lib
   ogon::`, `cargo check`, `rustfmt --edition 2021 src\asset_pipeline.rs
   src\lib.rs`; clippy по своим файлам при возможности; полные гейты не
   запускать. Zero-deps, MSRV 1.70, safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
