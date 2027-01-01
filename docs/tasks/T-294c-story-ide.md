# T-294c — STORY-003: Story workspace в редакторе (IDE сценариста) на `ScenarioDocument` (free `cheapseek/iceman-contributor-free`)

Контекст: `scenario.rs` (T-294a/b) уже даёт детерминированный
`ScenarioDocument` (главы/сцены/цели/переменные/диалоги) + OGON
round-trip/валидацию/ошибки; есть диалоговый граф `dialogue.rs` и
редактор с доковыми панелями (`ui_dock_ui`), Project Manager/OGON-only.
CJM (`docs/CJM_PRODUCT_GAPS.md`): сценарист должен работать в Story
workspace, а не в Word — главы/сцены/цели/диалоги/условия/эффекты/
предпросмотр, сохранение в `scripts/story.scenario.ogon` (OGON).
UI редактора должен развиваться параллельно системному коду.

## Ограничения
- Файлы (только они): `3tone/examples/editor/model.rs`,
  `3tone/examples/editor/app.rs`, `3tone/examples/editor/lang.rs`,
  `3tone/examples/editor/main.rs`, при необходимости новый
  `3tone/examples/editor/story.rs`. Без `rust/src/*` (scenario.rs не
  менять — если не хватает API, делайте тонкую обёртку в story.rs/
  model.rs и сообщите), без session.rs/collab/других examples/docs/git
  (T-290a активен в session.rs/collab/net_sim/platform_net).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe`. UI-строки RU/EN без
  mojibake, русский default.

## Задача
1. **Story workspace (dock-панель `Story` / `Сюжет`)**:
   - открыть/создать `ScenarioDocument` (новый документ + загрузка
     `scripts/story.scenario.ogon` из текущей папки проекта; сохранение
     через существующий OGON API с атомарной записью tmp+rename,
     транзакционно/с typed русскими ошибками; `.json` для story
     отклонять с подсказкой, файловый JSON не вводить);
   - дерево/список **глав → сцен → целей**, переменные с типами и
     начальными значениями; редактирование названий/описаний/ID с
     валидацией (уникальность/лимиты/пустые строки) и отменой/применением
     (кнопки + keyboard-хуки);
   - **диалоги**: список диалогов сцены (узлы/спикеры/реплики/выборы/
     условия/эффекты/next), добавление/удаление узла/реплики/выбора с
     проверкой ссылок; переключение стартового узла; отображение графа
     диалога в Node Graph или отдельной панели-списке (delegation к
     `dialogue.rs`/`scenario.rs` API);
   - **предпросмотр/валидация**: кнопка «Проверить сценарий» → typed
     ошибки `scenario.validate()` в консоли/статусе; «Предпросмотр сцены»:
     показать стартовую сцену, список целей/условий/эффектов и прогон
     диалога по шагам (текущий узел, реплики, выборы с условиями) с
     детерминированным выбором по умолчанию;
   - обработка отсутствия файла/битого OGON/неизвестной версии без
     частичных мутаций модели; лимиты (число глав/сцен/узлов — из
     scenario.rs), не блокировать UI.
2. **UI/layout**: панель доступна через toolbar/меню/dock (RU «Сюжет» /
   EN «Story»), корректная вёрстка 1024×640 и 1280×800 (скролл/клиппинг,
   без перехвата ввода после закрытия), статус/консоль логи без спама;
   сохранить существующие проекты/тесты (Project Manager, LAN-сессия,
   OGON-only, 158 editor tests).
3. **Тесты**: `examples/editor` — unit/интеграционные (InMemory/no-window):
   создание/редактирование/OGON round-trip save/load в temp, отклонение
   `.json`/битого OGON/транзакционность, валидация ошибок сценария,
   предпросмотр диалога (шаги/выборы/условия/эффекты), UI layout
   1024×640/1280×800, отсутствие регрессий существующих тестов.
4. Проверки: `cargo test --example editor`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние T-290a/T-305a игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `cargo doc --no-deps`,
   rustfmt. Отчёт по Agents.md с результатами/test counts/рисками; без
   мусора/отчётов в repo.
