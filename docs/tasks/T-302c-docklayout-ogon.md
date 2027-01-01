# T-302c — FORMAT-001c: убрать остаточный DockLayout↔JsonValue мост

Контекст: T-302a/b перевели CLI/редактор/проект/сцену на OGON, но
сохранение раскладки доков/workspace в `project.ogon` всё ещё идёт через
in-memory мост `DockLayout::to_json_str/from_json` + `json_to_ogon_value/
ogon_to_json_value` в `examples/editor/model.rs` (не файловый JSON, но
JSON-зависимость во внутреннем пути). Нужно заменить на нативный
OGON-кодек раскладки.

## Файлы (только эти)
- `3tone/rust/src/ui_dock.rs`
- `3tone/examples/editor/model.rs`
- при необходимости `3tone/examples/editor/lang.rs` (только новые
  RU/EN сообщения ошибок OGON-раскладки)
Без правок других rust/src, editor-файлов (app/session/main/story), docs, git.
(Запускать после завершения T-290c, который трогает model.rs.)

## Задача
1. В `ui_dock.rs` добавить нативный OGON-кодек `DockLayout`:
   - сериализация/десериализация через собственный `crate::ogon` (строгий
     формат, версия/schema, canonical/deterministic вывод), без
     `crate::json` в новом пути;
   - полная поддержка всех полей раскладки (dock-панели/табы/сплиты/
     размеры/фокус/активная вкладка/workspace-раскладки — что реально есть
     в `DockLayout`), round-trip без потерь;
   - валидация/лимиты/typed-ошибки (неизвестные поля/версия/NaN/Inf/
     дубликаты/выход за лимиты/битые ссылки на панели → ошибка без
     частичных мутаций); `Display`/`Error`; RU/EN сообщения в редакторе
     через lang/локализацию.
   - Тесты в `ui_dock.rs`: round-trip разных раскладок/workspace,
     canonical/determinism, отказы (JSON-документ отвергается, битые/
     неизвестные/несовместимая версия/лимиты), пустая/дефолтная раскладка.
2. В `examples/editor/model.rs`:
   - сохранение/загрузка `project.ogon` и workspace-раскладок идёт через
     новый OGON-кодек (встроенная секция/документ раскладки — как сейчас
     устроено в project.ogon);
   - удалить неиспользуемые после этого `json_to_ogon_value`/
     `ogon_to_json_value` (если больше нигде не нужны) и `JsonValue` импорт
     из model.rs; старые JSON-совместимые пути раскладки в редакторе не
     используются (legacy JSON-файл проекта по-прежнему отвергается).
   - обновить тесты, которые сравнивали `to_json_str()` (теперь OGON
     round-trip/строковое сравнение); сохранить поведение дефолтов/fallback
     и все существующие сценарии (project save/load, workspace switch,
     Story/World layout, LAN).
3. Проверки: `cargo test --lib ui_dock::`, `cargo test --example editor`
   (все ~166+), `cargo check`, `rustfmt --edition 2021` по своим файлам;
   полные гейты не запускать. production-grade: без unwrap/expect/TODO/
   паник в библиотечном коде, zero-deps, MSRV 1.70.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, риски. Без коммитов/push.
