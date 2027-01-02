# T-318b — MAT-002b: Materials workspace/панель в редакторе

Контекст: T-318a добавил нативный OGON-кодек `MaterialDesc` (`3tone.material`,
`to_ogon_string/from_ogon_str`, все типы `MaterialValue`/textures/PBR);
T-323a/b/c — PBR-параметры/шейдеры. В редакторе нет рабочего места
материалов (T-318 P0/P1). Нужна UI-панель материалов (не ломая toolbar:
лучше `Panel::Materials` в существующем Assets workspace или отдельная
панель/вкладка, доступная из Assets; 9-й top-level workspace не обязателен —
если добавляешь, проверь читаемость на 1024×640).

## Файлы (только editor)
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/lang.rs`
- `3tone/examples/editor/materials_ui.rs` (новый)
- `3tone/examples/editor/main.rs` (mod)
Без правок `rust/src/**` (T-338b2/T-325c заняты), docs, git.

## Задача
1. `materials_ui.rs` состояние/логика:
   - `MaterialsState`: список/библиотека `MaterialDesc` (или обёртка
     `EditableMaterial` с `MaterialDesc` + `PbrMaterialParams`/цвет/параметры
     + OGON path), выбранный материал, статус/ошибка, список файлов
     `<project_dir>/assets/materials/*.ogon` (или `assets/*.material.ogon` —
     выбери и задокументируй, атомарное сохранение), создание нового
     материала (имя ASCII по контракту MaterialDesc, дефолтные PBR:
     белый/0.55 roughness/0 metallic), дублирование/удаление/переименование
     (с валидацией), загрузка/сохранение через `MaterialDesc::to_ogon_string/
     from_ogon_str` (атомарная запись, JSON/битый OGON отвергаются в
     статус без паники, состояние не мутируется при ошибке).
   - Редактирование: albedo RGBA (поля/слайдеры/кнопки? минимум надёжные
     кнопки/поля), metallic, roughness, emissive RGB, texture slot
     (sampler → asset ref/путь, добавить/удалить), произвольные параметры
     MaterialDesc (float/vec2/vec3/vec4/int/bool) просмотр/редактирование
     или хотя бы PBR-набор + texture slot; PBR валидация через
     `PbrMaterialParams::validate/apply_to`, параметры синхронизируются с
     `MaterialDesc`; ошибки диапазонов/NaN в статус/лог.
   - Превью материала: цветовой swatch (albedo/emissive) + PBR-инфо
     (metallic/roughness), без GPU-шейдера; визуально читаемо.
2. UI: панель Materials в Assets workspace (доступ из Content/Assets,
   `PanelId::named("editor.materials")`), список материалов слева/сверху,
   свойства/редактор, кнопки New/Save/Load/Delete/Duplicate/Validate;
   скролл/клиппинг, RU/EN строки (RU основная), шрифты как Story/DCC;
   draw_list.validate() ok. Обновить dock/layout/panel match и тесты.
3. Тесты в `materials_ui.rs`/model/app: создание/редактирование/валидация
   параметров (валидные/NaN/out-of-range)) (без паники/мутации), save/load
   OGON round-trip + JSON/битый reject/атомарность, список файлов/
   сортировка/determinism, duplicate/delete, UI-отрисовка/клики на
   1024×640 и 1280×800, RU/EN; `cargo test --example editor` все зелёные
   (~186+).
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO в production-коде, zero-deps, MSRV 1.70, без новых
   allow. Живой визуал проверит владелец.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
