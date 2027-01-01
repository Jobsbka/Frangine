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
