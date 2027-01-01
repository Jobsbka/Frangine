# T-269 — OGON-001: Rust-ядро OGON/ogon (собственный графовый формат)

Причина: в `gres/ArxTech` есть собственный формат **OGON — Open Graph
Object Notation** и reference-библиотека `ogon` (C++ header-only, в legacy
спеке — AGON). OGON графо-ориентирован: узлы `@Type id [tag] (attrs)`,
гиперрёбра `# sources type> targets`, двунаправленные `<type1|type2>`,
порты/роли `NodeId:port@role`, ссылки `ref://`, base64, метаданные
`#!ogon`, `@include`, Schema, шаблоны/макросы, потоковые фреймы `*||*`.
Текущие Rust-схемы используют собственный строгий `json.rs` по историческому
правилу; для графов/сцен/редактора/пайплайнов нужно поднять OGON в Rust как
первоклассный формат и затем переводить схемы/инструменты на него (JSON
остаётся для внешнего обмена/импорта).

Ссылки (только чтение, НЕ копировать C++ код):
- `gres/ArxTech/ArxTech/дампы/OGON.txt` — спецификация формата;
- `gres/ArxTech/ogon/include/ogon/*.hpp` (graph/node/hyperedge/value/
  schema_parser/message_stream/base64/resolver/template), тесты
  `gres/ArxTech/ogon/tests/*.cpp` — сверка семантики;
- `gres/АрхТех/TaskContext.txt` — расширенный синтаксис гиперрёбер.

## Задача (paid DeepSeek)

Файл: новый `3tone/rust/src/ogon.rs` (**только он**; `lib.rs` НЕ трогай —
владелец добавит `pub mod agon;`, сообщи в отчёте).

Реализовать production-grade zero-deps safe-Rust ядро OGON v1:

1. **Модель**: документ (`OgonDocument`), граф (`OgonGraph`), узлы
   (`OgonNode`: type, id, tags, attributes), гиперрёбра (`OgonEdge`:
   однонаправленные/двунаправленные, тип(ы), endpoint'ы (node/port/role),
   attributes, tags), значения (`OgonValue`: Null/Bool/Int/Float/String/
   Ref/Base64/Array/Object), метаданные `#!` (version/author/description/
   custom), встраиваемые аннотации; API с doc-комментариями на английском.
2. **Парсер**: синтаксис OGON: `@Type id [tag] (key=value, ...)`,
   комментарии `//` (и `#` как гиперребро, не комментарий), строки/escape,
   числа/float/NaN-запрет, вложенные атрибуты/массивы, ref/base64,
   однонаправленные и двунаправленные гиперрёбра, списки endpoint'ов
   `NodeId:port@role`, `@include` (безопасное разрешение относительно
   корня/файла с защитой от обхода путей и лимитом; или явный typed отказ
   для небезопасных include), директивы `#!`, потоковые фреймы `*||*`,
   заготовки/разбор Schema и template/use (минимум: корректный typed
   разбор/ошибка, не stub).
3. **Сериализатор**: детерминированный вывод OGON v1 (стабильный порядок
   узлов/атрибутов/рёбер/тегов, корректное экранирование, round-trip
   parse→serialize→parse без потерь; сохранить ссылки/типы/порты/роли/теги/
   метаданные).
4. **Ошибки/лимиты**: typed `OgonError` + `Display` + `Error` (русские
   сообщения в стиле крейта, позиция строка/колонка/offset), лимиты
   размера/токенов/узлов/рёбер/endpoint'ов/глубины/длины строк/base64/
   include-файлов; защита от переполнений/циклов/битых входов; никаких
   паник/unwrap/expect/panic!/todo!/unimplemented!/TODO/FIXME/new allow в
   production.
5. **Интеграция/совместимость**: модуль автономен (только std); продумать
   API для конвертации Graph/Value/JSON↔OGON на будущее (не менять другие
   файлы); публичные контракты/инварианты задокументированы.
6. **Тесты**: успех/отказы/границы/детерминизм/round-trip/гиперрёбра
   (multi-endpoint, bidirectional, ports/roles)/теги/метаданные/base64/ref/
   include-безопасность/потоковые фреймы/лимиты/UTF-8/escape + детерминированный
   benchmark-smoke без `Instant`. Проверить: `rustfmt --edition 2021
   rust/src/ogon.rs`; компиляция/тесты модуля автономно
   `rustc --edition 2021 --test rust/src/ogon.rs -o ...` (вне crate, т.к.
   lib.rs не трогаем) и прогон тестов; отчёт по Agents.md с фактическими
   командами/результатами.

## T-277 — OGON-003: `Graph`/`Value` ↔ OGON, CLI `inspect-ogon`/`convert-graph` (paid DeepSeek)

Файлы (только они): `3tone/rust/src/ogon.rs` (только аддитивные API при
необходимости), новый `3tone/rust/src/ogon_graph.rs`, `3tone/rust/src/lib.rs`
(только `pub mod ogon_graph;` и необходимая doc-строка), `3tone/rust/src/main.rs`.

1. **Bridge Graph ↔ OGON**: конвертация `crate::Graph` (узлы, типы/виды,
   параметры `Value`, связи/порты, позиции/идентификаторы) в
   `OgonDocument`/`OgonGraph` и обратно; детерминированный канонический
   формат (узлы `@Node`, `@NodeKind`/`@Value` при необходимости, связи
   гиперрёбрами с портами/ролями, метаданные `#!ogon` + `format`/`schema`),
   стабильный порядок, валидация и typed `OgonGraphError` (RU `Display` +
   `Error`), лимиты/NaN/Inf/дубликаты/неизвестные типы/битые ссылки;
   round-trip Graph→OGON→Graph без потери семантики и с `Graph::validate()`
   (или эквивалентной проверкой). Использовать `crate::ogon`, не писать
   второй парсер и не использовать JSON внутри `.ogon`.
2. **CLI**:
   - `inspect-ogon <file.ogon>` — сводка (версия/метаданные, число узлов и
     гиперрёбер, типы/теги), exit 0/2 как у остальных команд;
   - `convert-graph <in.graph.json|in.graph.ogon> <out.graph.ogon|out.graph.json>`
     — детерминированная конвертация JSON↔OGON (JSON — только внешний
     обмен/импорт; OGON — первый класс);
   - `validate-graph <file>` и `run-graph <file>` должны принимать и
     `.json`, и `.ogon` (определение формата по расширению/заголовку
     `#!ogon`, понятная ошибка при несоответствии);
   - обновить `--help`; без изменения поведения существующих JSON-команд.
3. **Проверки**: `cargo test --lib ogon_graph::`, `cargo test --lib ogon::`,
   `cargo test --bins`, `cargo clippy --all-targets -- -D warnings`,
   `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt по своим файлам.
   Production без unwrap/expect/panic/TODO/new allow/unsafe; отчёт по
   Agents.md с фактическими результатами.

## T-278 — OGON-004: `NativeScene` ↔ OGON bridge (free `cheapseek/iceman-contributor-free`)

Файл (только он): `3tone/rust/src/native_scene.rs` (тесты в том же модуле;
без `lib.rs`/docs/прочих файлов — `ogon` уже подключён в `lib.rs`).

Добавить аддитивные методы `NativeScene`:
- `to_ogon`/`to_ogon_string` — детерминированная сериализация сцены в
  `OgonDocument`/строку OGON через `crate::ogon` (метаданные `format`/
  `schema`/`version`, имя/seed, материалы, объекты с id/модулем/материалом/
  мотором/слоем/коллайдером/seed/config, свет, частицы, террейн, небо —
  всё, что хранит `NativeScene`; узлы `@Scene/@Material/@Object/@Light/
  @Terrain/@Sky/...`, вложенные значения в атрибутах, ссылки/гиперрёбра где
  уместно; без JSON и без потери полей);
- `from_ogon`/`from_ogon_str` — разбор OGON обратно в `NativeScene` с полной
  валидацией (версия/схема/дубликаты id/NaN/Inf/лимиты/типы/ссылки),
  typed `NativeScene`-совместимая ошибка (RU `Display` + `Error`, можно
  отдельный enum `OgonSceneError`), без частичных мутаций;
- round-trip `NativeScene -> OGON -> NativeScene` равен исходному (сравнение
  по существующим `PartialEq`/полям), устойчивость к порядку и лишним
  пробелам, отказы на битых входах, детерминизм, benchmark-smoke без
  `Instant`; сохранить все существующие API/JSON-методы и тесты.
Проверки: `cargo test --lib native_scene::`, `cargo check`, `cargo clippy
--all-targets -- -D warnings` (в native_scene.rs 0 ошибок), `cargo
+1.70.0-x86_64-pc-windows-gnu check --all-targets`, rustfmt. Production без
unwrap/expect/panic/TODO/new allow/unsafe; отчёт по Agents.md.

## T-280 — OGON-005: `NativeAsset` ↔ OGON bridge (free `cheapseek/beam-contributor`)

Файл (только он): `3tone/rust/src/native_asset.rs` (тесты в том же модуле;
без `lib.rs`/docs/прочих файлов — `ogon` уже подключён в `lib.rs`).

Добавить аддитивные методы `NativeAsset`:
- `to_ogon`/`to_ogon_string` — детерминированная сериализация всего
  `NativeAsset` (версия/схема/метаданные, `NativeAxis/NativeAxes/NativeUnits`,
  `NativeMesh`/`NativeSubmesh`, `NativeMaterial`, `NativeSkeleton`/joints,
  `NativeSkin`/`NativeSkinningMode`, `NativeAnimation`, все поля и
  коллекции) через `crate::ogon` в каноническом порядке; узлы
  `@NativeAsset/@Mesh/@Submesh/@Material/@Joint/@Skin/@Animation/...`,
  значения/вложенные атрибуты без JSON внутри `.ogon`; без потери полей;
- `from_ogon`/`from_ogon_str` — разбор обратно в `NativeAsset` с полной
  валидацией (версия/схема/дубликаты id/NaN/Inf/лимиты/индексы/ссылки),
  typed `OgonAssetError` с русским `Display` + `Error` (или расширение
  существующего), без частичных мутаций;
- round-trip `NativeAsset -> OGON -> NativeAsset` равен исходному (по
  существующим `PartialEq`/полям), устойчивость к порядку/пробелам, отказы
  на битых входах, детерминизм, benchmark-smoke без `Instant`; сохранить
  все существующие JSON/API/тесты.
Проверки: `cargo test --lib native_asset::`, `cargo check`, `cargo clippy
--all-targets -- -D warnings` (в native_asset.rs 0 ошибок), `cargo
+1.70.0-x86_64-pc-windows-gnu check --all-targets`, rustfmt. Production без
unwrap/expect/panic/TODO/new allow/unsafe; отчёт по Agents.md.

## T-282 — OGON-006: проект редактора в OGON (first-class), JSON — импорт/обмен (paid DeepSeek)

Файлы (только они): `3tone/examples/editor/model.rs`,
`3tone/examples/editor/app.rs`, `3tone/examples/editor/lang.rs`
(без `3tone/rust/src/**`, docs, прочих файлов, git; `threetone::ogon` уже
экспортируется из библиотеки).

1. **Формат проекта**: добавить `project_ogon_string()`/`project_to_ogon()`
   и `parse_project_ogon()`/`parse_project_ogon_for()` в `EditorModel` через
   `threetone::ogon` (без JSON-строк внутри `.ogon`, без второго парсера):
   метаданные `#!ogon version 1.0` + `#!format "3tone.editor.project"` +
   `#!schema`; в OGON представить весь `PROJECT_SCHEMA`-проект: language,
   theme, workspace, bottom_collapsed, dock layout + все per-workspace
   layout'ы (split/floating/tabs), graph (узлы с id/kind/position/
   parameters, связи с портами — узлами `@Node`/гиперрёбрами или
   каноническими вложенными значениями), viewport (yaw/pitch/distance/
   target/running/paused/phase/mesh_shape/texture_preview). Детерминированный
   порядок, полная валидация при импорте (схема/версия/дубликаты/NaN/Inf/
   лимиты/неизвестные kind/порты/битые ссылки), typed/локализованные ошибки
   RU/EN через существующие `lang::msg_*` (без паник/частичных мутаций).
2. **Save/Load**: `default_project_path()` → `3tone_editor_project.ogon`;
   `save_to_path` пишет OGON по умолчанию (детерминированно, атомарно как
   сейчас); `load_from_path` определяет формат по расширению/заголовку:
   `.ogon` — `parse_project_ogon`, `.json` — существующий JSON как
   внешний импорт/обмен; ошибки несовпадения формата понятные; обновить
   статус/логи/подсказку Project-меню, если нужно; `parse_project_json` и
   JSON-тесты сохранить как импорт/обмен.
3. **Тесты**: OGON round-trip проекта (сохранение → загрузка → побайтовое
   равенство OGON и эквивалентность состоянию), все workspace layout'ы,
   пустой/большой граф, параметры всех видов, отказы (битый OGON/неверная
   схема/неизвестный kind/NaN/дубликаты/ссылки/порты/JSON-заголовок в
   `.ogon`), JSON-импорт по-прежнему работает, детерминизм, benchmark-smoke
   без `Instant`; существующие 113+ тестов `cargo test --example editor` не
   ломать.
4. **Проверки**: `cargo test --example editor`, `cargo check`, `cargo clippy
   --all-targets -- -D warnings` (в ваших файлах 0 ошибок; внешние
   игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, rustfmt по своим файлам. Production без
   unwrap/expect/panic/TODO/new allow/unsafe; отчёт по Agents.md.

## T-283 — OGON-007: OGON-сцена в CLI и редакторе (paid DeepSeek)

Файлы (только они): `3tone/rust/src/main.rs`,
`3tone/examples/editor/model.rs`, `3tone/examples/editor/app.rs`,
`3tone/examples/editor/lang.rs`, `3tone/examples/editor/main.rs` (только
doc-комментарий про путь проекта). Без `3tone/rust/src/native_scene.rs`,
`lib.rs`, docs, git; `NativeScene::{to_ogon, to_ogon_string, from_ogon,
from_ogon_str}` уже реализованы (T-278), `threetone::ogon` доступен.
Другие агенты могут временно ломать test-target в `ga_backend/lower.rs` —
если сборка заблокирована внешним файлом, проверяй в изолированной
temp-копии и сообщи; мусор в репозитории не оставлять.

1. **CLI (`main.rs`)**:
   - `convert-scene <in.native.json|in.native.ogon> <out.native.ogon|out.native.json>`:
     детерминированная конвертация JSON↔OGON через существующие
     `NativeScene::from_json_str/to_json_str/from_ogon_str/to_ogon_string`;
     определение формата по расширению/заголовку (`#!ogon` / `{`), понятные
     русские ошибки несоответствия; атомарная/обычная запись как у других
     команд; exit 0/2.
   - `validate-scene` и `inspect-scene` должны принимать и `.json`, и
     `.ogon` (сохранить поведение `--json` для JSON-режима; для `.ogon`
     либо поддержать `--json`-отчёт, либо понятную русскую сводку; без
     ложного парсинга OGON как JSON); обновить `--help`.
2. **Редактор (`examples/editor`)**:
   - Location Save пишет OGON по умолчанию: путь
     `3tone_editor_project.location.native.ogon` рядом с путём проекта
     (функция пути по аналогии с `default_project_path`), атомарно (tmp +
     rename); `location_load` определяет формат по расширению/заголовку:
     `.ogon` — `NativeScene::from_ogon_str`, `.json` — существующий JSON
     как импорт/обмен; ошибки несовпадения формата/валидации — понятные
     RU/EN, без частичных мутаций сцены.
   - Обновить подсказки/статусы/логи и `default_project_path`/док-строки
     (`.ogon`), сохранить совместимость существующих JSON-методов и тестов;
     обновить тесты редактора: Location round-trip `.ogon` (сцена/seed/
     выбранный объект/трансформации), legacy `.json` load, отказы.
3. **Тесты CLI**: успешный `convert-scene` JSON→OGON→JSON с сохранением
   полей/объектов/материалов/моторов/света/террейна; `validate-scene` и
   `inspect-scene` на `.ogon`; битые файлы/несовпадение расширения/заголовка —
   exit 2; временные файлы создавать в `%TEMP%` и удалять.
4. **Проверки**: `cargo test --bins`, `cargo test --lib native_scene::`,
   `cargo test --example editor` (120+ passed), `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (в ваших файлах 0 ошибок;
   внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt
   по своим файлам. Production без unwrap/expect/panic/TODO/new allow/unsafe;
   отчёт по Agents.md.
