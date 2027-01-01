# T-317b — ASSET-PIPE-001b: Asset Browser/манифест в редакторе (UI к T-317a)

Контекст: T-317a сделал `rust/src/asset_pipeline.rs`:
`scan_assets(root, project_id, project_name) -> AssetManifest`,
`validate_manifest`, `reimport_plan`, `import_asset(_with_options)`,
`write_manifest_atomic`, `AssetManifest::to_ogon_string/from_ogon_str`,
`AssetEntry` (id/kind/path/size/hash/deps/imported_from), `AssetKind`.
В редакторе есть Assets workspace (Content/Inspector), но нет отображения
проектного asset-манифеста/импорта/валидации. Нужна UI-интеграция.

## Файлы (только editor)
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/lang.rs`
- `3tone/examples/editor/assets_ui.rs` (новый: состояние/логика/отрисовка
  asset-браузера по образцу story.rs/dcc.rs, если удобно)
- `3tone/examples/editor/main.rs` (только подключение модуля)
Без правок `rust/src/**` (asset_pipeline готов; если не хватает API — опиши в
отчёте), docs, git. (Другие агенты работают в rust/src/navgrid.rs,
asset_pipeline.rs/ga_dcc.rs/pack.rs/ui_dock.rs, gltf.rs/lib.rs — не
пересекается.)

## Задача
1. Состояние в модели (`EditorModel`): `asset_browser` (новый
   тип/структура): `manifest: AssetManifest` (или Option), `selected:
   Option<AssetId>`, `status/error`, `reimport_plan`/summary, `dirty`,
   `filter`/поиск (опционально), лимиты на отображаемые строки/скролл;
   инициализация/сброс при смене проекта; `refresh_assets` (скан
   `project_dir/assets` через `scan_assets` с project id/name из
   project.ogon или разумными дефолтами; ошибки в статус/лог без паники),
   `validate_assets` (`validate_manifest`), `write_manifest`
   (`write_manifest_atomic` в `<project_dir>/assets/manifest.ogon` —
   строго OGON, атомарно; ошибки в лог/статус), `reimport_assets`
   (`reimport_plan` → отчёт changed/missing/added), `import_asset_from`
   (источник — выбранный файл/путь: без диалога ОС можно импортировать из
   буфера/строки пути? проще: `import_asset(&source, project_dir, None)` +
   опционально overwrite через явный параметр; обновить manifest/refresh;
   проверить path-safety/ошибки; в UI — кнопка/подсказка, если нет
   источника — понятная ошибка).
   Сохранение/загрузка проекта не должна ломаться: manifest читается/пишется
   отдельным `assets/manifest.ogon` (или встраивается в project bundle —
   выбери и задокументируй; главное OGON-only, без JSON).
2. Assets workspace UI (расширение существующей панели Content/Inspector
   или отдельная панель в Assets workspace — не ломать World/Nodes/
   Location/Rigging/Model/Diagnostics и их layout-тесты; можно добавить
   секцию/панель `Panel::AssetManifest` с persisted id или переиспользовать
   Inspector в Assets workspace):
   - список ассетов проекта: kind, путь, size, hash (коротко), deps count;
     выбор строки → детали в Inspector (id/kind/path/size/hash/deps/
     imported_from), скролл/лимит строк; счётчики (entries/bytes).
   - кнопки: Обновить (scan), Проверить (validate), Сохранить манифест,
     План реимпорта (changed/missing/added в статус/лог), Импорт (если
     задан источник/по выбранному пути из content dir — добавь поле/кнопку
     с безопасным поведением). Ошибки (нет project_dir/assets, JSON-манифест,
     path escape, лимиты, битый OGON) — в статус/лог/консоль, без паники.
   - статус/ошибка в панели; RU/EN строки (RU основная); читаемость/шрифты
     как в Story/DCC; drawing через UiDrawList с клиппингом/скроллом;
     draw_list.validate() ok.
3. Тесты (в `assets_ui.rs`/model/app): временный проект с `assets/` и
   файлами (png/ogon/wav и т.п.), scan → записи/сортировка/детерминизм;
   выбор/детали; validate/write_manifest atomic/OGON round-trip; reimport
   plan detects changed/missing/added; import копирует файл и обновляет
   manifest/отказ при коллизии/escape; ошибки (битый manifest/JSON/
   отсутствующий каталог/невалидные данные) не паникуют и видны в статусе;
   UI-тесты (Assets workspace рисует список/детали, клики кнопок/строк
   работают, 1024×640 и 1280×800, RU/EN); временные файлы чистить.
   `cargo test --example editor` — все зелёные.
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO в production-коде, zero-deps, MSRV 1.70.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно на экране/как проверить, риски. Без
коммитов/push.
