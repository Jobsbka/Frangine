# T-318d — MAT-002d: MaterialLibrary core (скан/индекс/OGON) в material.rs

Контекст: T-318a — OGON-кодек `MaterialDesc` (`3tone.material`, to/from
ogon string), T-318b — Materials UI в редакторе (сканирует
`assets/materials/*.ogon` вручную в editor). Нужно production-ядро
библиотеки материалов в `material.rs`: сканирование каталога, индекс/
манифест OGON, дубликаты/ошибки/атомарность, чтобы editor/CLI/asset pipeline
использовали единый код (zero-deps, лимиты, typed-ошибки).

## Файлы (только этот)
- `3tone/rust/src/material.rs`
Без правок lib.rs/других rust/src (editor — T-325d; ai.rs — T-324e;
physics.rs — T-325f; material_graph.rs+lib.rs — T-338b4; pack.rs/main.rs —
T-328c; audio_nodes/dsp — T-320e; replay.rs — T-330b/d; locale.rs — T-327c;
midi.rs — T-320f; navgrid.rs — T-324f; gltf.rs — свободен), docs, git.

## Задача
1. В `material.rs` аддитивно (typed `MaterialLibraryError` или расширение
   MaterialError с Display/Error):
   - `MaterialLibraryEntry { name (MaterialDesc::name), relative_path
     (assets/materials/...material.ogon), hash (FNV-1a64 hex или аналог),
     size, description? }` и `MaterialLibrary { materials: BTreeMap<String,
     MaterialLibraryEntry> }`:
     - `scan_materials_dir(project_root: &Path) -> Result<MaterialLibrary,
       ...>`: детерминированный обход `<project_root>/assets/materials`
       (если каталога нет — пустая библиотека или ошибка? задокументируй:
       пустая библиотека), только `.ogon` (регистронезависимо), безопасные
       пути/без symlink escape/лимиты (файлов/размера/имени), парсинг
       `MaterialDesc::from_ogon_str` (JSON/битый/неверный формат →
       ошибка с путём; лимиты), уникальность имён (дубликат имени в разных
       файлах → typed DuplicateName/ошибка без частичной библиотеки);
       сортировка по name/path; hash/size содержимого.
     - `validate_library` (имена/пути/лимиты/дубликаты); `get(name)`;
       `names()`/`len`; `load_material(project_root, name) -> MaterialDesc`;
       `save_material(project_root, &MaterialDesc) -> MaterialLibraryEntry`
       (атомарная запись `<project_root>/assets/materials/<name>.material.ogon`
       temp+rename, валидация имени/лимитов, ошибка без частичного файла;
       overwrite разрешён/запрещён? задокументируй: atomic replace);
       `remove_material(project_root, name) -> Result<...>` (удаление файла
       по индексу/имени с проверкой пути; ошибки).
     - `to_ogon_string/from_ogon_string` для индекса библиотеки (формат
       `"3tone.material.library"`, schema 1, canonical/детерминизм,
       round-trip entries, JSON reject, ошибки/лимиты) — индекс можно
       сохранять в `assets/materials/library.ogon` (и scan игнорирует сам
       индекс? исключить файл индекса из материалов, как asset manifest).
   - Тесты (temp-каталоги в std::env::temp_dir с уникальным именем и
     cleanup): scan пустого/нескольких материалов/сортировка/игнор
     не-.ogon/индекс исключён; save→scan→load round-trip; дубликаты имён/
     битый/JSON файл/лимиты/пути; atomic save cleanup; remove/отсутствующий;
     индекс OGON round-trip/JSON reject/лимиты; существующие 46+ тестов
     material зелёные; без unwrap/expect/panic/TODO/новых allow; zero-deps;
     MSRV 1.70; safe Rust.
2. Проверки: `cargo test --lib material::`, `cargo check`, `rustfmt
   --edition 2021 src\material.rs`, clippy по material.rs; полные гейты не
   запускать.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
