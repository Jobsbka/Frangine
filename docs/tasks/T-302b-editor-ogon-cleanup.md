# T-302b — FORMAT-001b: редактор читает/пишет только OGON; убрать JSON-форматы из внутренних путей (paid DeepSeek)

Причина: решение владельца 01.01.2027 — JSON не является внутренним
форматом (первый прод-релиз, 0 пользователей); OGON — единственный
внутренний формат, JSON — только явный внешний конвертер
(`convert-graph`/`convert-scene` в CLI). T-302a уже убрал JSON из обычных
CLI-команд (done). В редакторе остались legacy JSON-пути:
- `model.rs`: `save_to_path` выбирает JSON по расширению `.json`;
  `load_from_path`/`detect_project_format` принимают `.json`/JSON-заголовок;
  `Save As`/форматы файлов включают `JSON (.json)`; Project Manager
  экспортирует/импортирует legacy `project.json` (`project_manager_*_json*`);
  `scene` save/load (`save_to_path`/`load_from_path`/`detect_scene_*`)
  принимают `.json`/JSON.
- `location.rs`: `LocationState::save_to` пишет `to_json_pretty()`,
  `load_from` читает `NativeScene::from_json_str` — внутренняя локация
  должна быть OGON (`to_ogon_string`/`from_ogon_str`).
- `lang.rs`/`app.rs`: кнопки/пункты/строки legacy JSON импорта/экспорта и
  выбора формата JSON.

## Ограничения
- Файлы (только они): `3tone/examples/editor/model.rs`,
  `3tone/examples/editor/app.rs`, `3tone/examples/editor/lang.rs`,
  `3tone/examples/editor/location.rs`,
  `3tone/examples/editor/location_scene.rs`,
  `3tone/examples/editor/main.rs`, `3tone/examples/editor/scene.rs`.
  Без session.rs/collab.rs/lib.rs/rust/src/*/документов/git (T-303c
  ga_backend, T-313 cga_showcase/platform_cuda/lib, T-314 example —
  не пересекаются).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`.
- Не ломать LAN-сессию (T-289): `session.rs` не трогать; session-связанные
  вызовы локации/сцены в model/app должны продолжать работать (канонический
  путь `scenes/location.native.ogon`).

## Задача
1. **Проект (`model.rs`)**:
   - `save_to_path` всегда пишет OGON (`project_ogon_string`); путь с
     расширением `.json` для сохранения проекта — понятная русская ошибка
     (или явный отказ), без тихой записи JSON; Save As формат только
     OGON (`project.ogon`), убрать `JSON (.json)` из списка форматов.
   - `load_from_path`/`detect_project_format`: принимать только OGON
     (`.ogon`/`#!ogon`); `.json`/JSON-содержимое → понятная русская
     ошибка с подсказкой, что JSON — внешний формат (конвертация вне
     редактора/через CLI), без частичных мутаций.
   - Project Manager: убрать/выключить legacy `project.json`
     import/export операции и их UI-кнопки/строки (или заменить на
     понятное сообщение об отказе — но не оставлять рабочий JSON-путь);
     clean API/тесты без мёртвых неиспользуемых функций (dead_code
     warning = ошибка при `-D warnings`).
   - Scene save/load в редакторе: только OGON (`scenes/location.native.ogon`
     и т.п.); `.json`/JSON → понятная ошибка; `SceneFileFormat` можно
     свести к OGON-only или удалить JSON-ветку.
   - Обновить/удалить JSON-тесты, заменив на OGON-тесты: round-trip
     проекта/сцены, отказ JSON (проект/сцена, `.json` и JSON в `.ogon`),
     транзакционность (ошибка не меняет модель), Save As/remote пути.
2. **Локация (`location.rs`)**: `save_to` → `NativeScene::to_ogon_string`
   (pretty/канонический OGON), `load_from` → `from_ogon_str`; валидация/
   атомарная запись/ошибки как раньше; обновить тесты/временные пути на
   `.ogon`; JSON-файл локации → понятная ошибка.
3. **UI/строки (`app.rs`, `lang.rs`)**: убрать JSON-пункты/кнопки/форматы,
   RU/EN строки без mojibake; подсказки про OGON-first; не ломать
   вёрстку 1024×640/1280×800 и существующие UI-тесты (обновить те, что
   ожидали JSON).
4. **main.rs**: только doc-комментарий (если ещё упоминает legacy JSON в
   редакторе) — обновить.
5. Проверки: `cargo test --example editor` (все тесты + новые, включая
   LAN/session тесты), `cargo check`, `cargo clippy --all-targets --
   -D warnings` (0 ошибок в ваших файлах; внешние активные T-303c/T-313/
   T-314 игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt по изменённым файлам.
   Отчёт по Agents.md с фактическими результатами/test counts/рисками;
   без мусора/отчётов в repo.
