# T-338a2 — GA-DCC-001b: рабочее место «Модель/DCC» в редакторе

Контекст: T-338a1 сделал ядро `ga_dcc.rs` (`DccPrimitive` Box/Plane/
Cylinder/UvSphere/Torus, `DccDocument` с `EditableMesh`/`Selection`/
`CommandHistory`, `apply_command`/`apply_batch`/`undo`/`redo`/`to_ogon_string`/
`from_ogon_str`/`stats`/`to_mesh_asset`). `mesh_edit.rs` уже умеет
extrude/inset/bevel/loop-cut/weld/flip/normals/UV/materials. Нужно рабочее
место в редакторе (T-338a, утверждённая фича встроенного GA-Blender).

## Файлы (только editor)
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/lang.rs`
- `3tone/examples/editor/dcc.rs` (новый, по образцу `story.rs`: состояние
  панели/логика/отрисовка DCC-панели, чтобы не раздувать app.rs)
- `3tone/examples/editor/main.rs` (только если нужно подключить модуль/CLI)
Без правок `rust/src/**` (ga_dcc уже готов; если не хватает API — опиши в
отчёте, не меняй ядро), docs, git. Другие агенты работают в
`rust/src/asset_pipeline.rs` + `lib.rs` — не пересекается.

## Задача
1. Workspace `Model` (RU «Модель», EN «Model», persisted id `"dcc"`; не
   ломать legacy `"model"`→World в `parse_for`, если тесты ожидают):
   - добавить вариант `Workspace::Model` + label/id/parse/ALL/index,
     WorkspaceContext/DocumentKind (или корректно встроить в существующие
     перечисления), default layout (например Outliner/Viewport/Inspector +
     DCC-панель + Console; панель DCC с persisted id `"dcc"` через
     `PanelId::named`, `Panel::ALL`/home_workspace/BOTTOM_TABS и все
     исчерпывающие match в model/app; обновить тесты поиска/раскладок/
     переключения workspace).
   - toolbar/переключатель workspace в app.rs должен вмещать 7 воркспейсов
     на 1024/1280 (проверить существующие layout-тесты; при необходимости
     компактные подписи/ширина, без ломки читаемости).
2. DCC-панель (новый `dcc.rs` + отрисовка в app.rs, стиль/шрифты как Story/
   Rigging, RU/EN, кликабельные кнопки, статус/ошибки в консоль/статус):
   - выбор примитива (Box/Plane/Cylinder/UvSphere/Torus) и создание/замена
     документа (`DccDocument::set_primitive`/`add_primitive`), параметры
     по умолчанию валидные; статистика (V/E/F, bounds, centroid).
   - операции редактирования: Extrude faces, Inset faces, Bevel edges,
     Loop cut, Weld/snap?, Flip faces, Recalculate normals (через
     `DccDocument::apply_command`/`apply_batch` с выбранными face/edge id;
     если нет выделения — детерминированно выбрать первый подходящий
     элемент или понятная ошибка), Undo/Redo, Validate.
   - сохранение/загрузка документа через `to_ogon_string`/`from_ogon_str`
     в проект: `scenes/mesh.ga.dcc.ogon` (или `assets/mesh.ga.dcc.ogon` —
     согласовать с project layout; атомарная запись как Story), ошибки
     JSON/битого файла в лог/статус без паники.
   - **визуальный предпросмотр меша** в DCC-панели (или отдельной области
     панели): ортографическая/перспективная проекция вершин/рёбер/граней
     меша в прямоугольник панели через UiDrawList (линии/полигоны/точки,
     без GPU-конвейера), вращение/масштаб по необходимости; результат
     должен быть визуально читаем (wireframe/shaded) — владелец проверит
     скриншотом вживую.
   - локализация RU/EN всех новых строк; RU по умолчанию.
3. Тесты: unit-тесты в `dcc.rs`/model/app (создание примитивов, extrude/
   undo/redo, save/load OGON round-trip и отказ JSON, переключение
   Workspace::Model/раскладка 1280×800 и 1024×640, отрисовка/валидность
   draw_list, ошибки без паники); обновить существующие тесты на 7
   воркспейсов. `cargo test --example editor` — все зелёные.
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO в production-коде (в тестах можно), zero-deps,
   MSRV 1.70, без новых `#[allow]` без причины.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что именно видно на экране/как проверить, риски. Без
коммитов/push.
