# T-286 — PROJECT-001: Project Manager / Save As / папка проекта (paid DeepSeek)

Причина: CJM-ревизия 01.01.2027: редактор хранит проект в
`%TEMP%\opencode\3tone_editor_project.*`, не умеет New/Open/Save As в
пользовательскую директорию и не имеет структуры проекта. Для командной
работы и релиза нужен нормальный файловый сценарий (без `%TEMP%`-игрушки).

## Ограничения
- Файлы (только они): `3tone/examples/editor/model.rs`,
  `3tone/examples/editor/app.rs`, `3tone/examples/editor/lang.rs`,
  `3tone/examples/editor/main.rs` (без `3tone/rust/src/**`, docs, git;
  `collab.rs`/`lib.rs` сейчас правит другой агент — не трогать).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic!/todo!/TODO/FIXME/new #[allow]/unsafe`.
- Мусорные файлы/отчёты в репозитории не создавать; тестовые каталоги
  только в `%TEMP%` с очисткой (RAII).

## Задача
Сделать полноценный проектный сценарий редактора (in-editor Project
Manager, без внешних диалоговых API ОС — свой UI-браузер директорий):

1. **Модель проекта**:
   - проект = директория с манифестом `project.ogon` (текущий OGON-проект
     редактора) и сценой локации `scenes/location.native.ogon` (OGON;
     legacy `.json` в директории проекта — только импорт по явному выбору,
     если файл есть/выбран); поддиректории `scenes/`, `assets/`, `scripts/`,
     `saves/` создаются при создании/сохранении проекта (std::fs,
     create_dir_all; ошибки — типизированные/локализованные RU/EN).
   - `EditorModel` хранит `project_dir: PathBuf` (директория проекта) и
     производные `project_path()` = `<dir>/project.ogon`,
     `location_path()` = `<dir>/scenes/location.native.ogon`; убрать
     зависимость от `%TEMP%\opencode` как обязательного места проекта.
     Для первого запуска без проекта использовать видимую пользовательскую
     директорию по умолчанию (`<USERPROFILE>/Documents/3ToneProjects/Untitled`
     или `HOME/3ToneProjects/Untitled`, fallback — текущая директория),
     создавая её только при сохранении/создании.
   - Recent-проекты: ограниченный список (например 8) директорий проектов в
     пользовательском конфиге (`APPDATA`/`HOME/.config/3tone/editor_recent.ogon`
     или аналог, fallback во временную директорию; OGON или строка-формат
     без JSON-зависимости), детерминированный порядок, очистка недоступных,
     запись атомарно; ошибки не ломают запуск.
2. **Project Manager UI (EditorApp)**:
   - кнопка/пункт «Проекты…» в верхней панели/меню Project: модальное окно
     (или панель поверх) с:
     * **New Project**: выбор родительской директории встроенным
       браузером папок (список директорий, переход вверх/внутрь, быстрые
       кнопки Домашняя/Документы/Рабочий стол/диски/текущая) + кнопка
       создания `NewProject`, `NewProject2`… (или выбор пустой папки) —
       создаёт структуру и открывает пустой/базовый проект;
     * **Open Project**: браузер директорий; открыть можно папку с
       `project.ogon` (и/или сам файл `project.ogon`); при отсутствии
       манифеста — понятная ошибка; загрузка проекта + сцены локации, если
       она есть;
     * **Save As**: выбор директории тем же браузером, запись текущего
       проекта в `project.ogon` + `scenes/location.native.ogon` атомарно
       (tmp+rename), обновление `project_dir` и recent;
     * список recent-проектов с быстрым открытием.
   - Сохранение/загрузка проекта остаются OGON (`project_ogon_string`/
     `parse_project_ogon`), локация — OGON (`NativeScene::to_ogon_string`/
     `from_ogon_str`, уже подключено T-283); JSON-методы сохранить как
     импорт/экспорт.
   - `Save`/`Ctrl+S` пишет в текущую `project_dir`; `Open`/`Ctrl+L` и
     `New`/`Ctrl+N` используют Project Manager/текущий выбор; ошибки
     локализованы RU/EN, без частичных мутаций состояния (неудачный
     Save As/Open не меняет открытый проект).
   - Поддержать запуск `editor --project <path>` в `examples/editor/main.rs`
     (path = директория проекта или путь к `project.ogon`) для быстрого
     открытия конкретного проекта; без аргумента — поведение по умолчанию;
     обновить doc-комментарии.
3. **Тесты** (в модулях editor):
   - создание проекта в temp-директории: структура `project.ogon`,
     `scenes/location.native.ogon`, `assets/`, `scripts/`, `saves/`;
     round-trip Save As/Open с сохранением графа/раскладки/вьюпорта/сцены;
   - New/Open/Save As не оставляют частичных мутаций при ошибке
     (недоступная/невалидная директория, битый `project.ogon`, отсутствие
     манифеста, конфликт форматов);
   - recent-проекты: добавление/дедупликация/лимит/недоступные, атомарность;
   - Project Manager UI: навигация по директориям/выбор/New/Open/Save As
     через модельные вызовы; существующие 122+ теста editor не ломать;
     детерминизм, benchmark-smoke без `Instant`.
4. **Проверки**: `cargo test --example editor` (122+ passed), `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (в ваших файлах 0 ошибок;
   внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt
   по своим файлам. Отчёт по Agents.md.
