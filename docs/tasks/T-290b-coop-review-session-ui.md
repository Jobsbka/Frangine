# T-290b — COOP-004b: UI сессии (lobby/аудит/история/комментарии/ревью)

Контекст: LAN-кооп редактора работает (сессии, lease, presence, чат? нет,
audit из T-290a в `CollabAudit`), session modal показывает host/peers/leases.
Нужно расширить UI/модель сессии: лобби/состояние, аудит/история ревизий,
локальные комментарии/заметки ревью (для командного CJM), роли/presence,
без ломки живой LAN-сессии и существующих тестов.

## Файлы (только editor)
- `3tone/examples/editor/session.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/app.rs`
- `3tone/examples/editor/lang.rs`
- при необходимости `3tone/examples/editor/coop_ui.rs` (новый)
Без правок `rust/src/**` (другие агенты: `ai.rs` — T-324c; новый
`scenario_runtime.rs`+lib.rs — T-332a), docs, git.

## Задача
1. Модель/состояние ревью:
   - Хранить историю/аудит сессии (из `CollabAudit`/host events/revision
     commits: ревизия, кто/роль, операция/объект/результат, время сессии —
     bounded ring/лимит, детерминированный порядок) и **ревью-комментарии**:
     `ReviewComment { id, revision (u64), author/name, role?, text,
     created_tick/seq, resolved: bool }` с лимитами длины текста/кол-ва;
     добавление/редактирование(резолв/удаление) комментариев; сохранение/
     загрузка в проект OGON (например `saves/review.ogon` или
     `scripts/review.ogon` — строгий `OgonDocument`, format
     `"3tone.coop.review"`, schema 1, атомарная запись, JSON reject) —
     либо встроить в project bundle; не ломать project save/load.
   - Роли/presence: отображать/менять роль (Host/Editor/Viewer где
     применимо; host UI), список участников/lease, статус подключения
     (Idle/Hosting/Discovering/Joining/Reconnecting/InSession/Error) —
     использовать существующее состояние, добавить отображение/подсказки.
2. UI в session modal/панели:
   - Секции Lobby/Участники (имя/роль/статус/выбранный объект/lease),
     Аудит/История ревизий (последние N событий), Ревью/Комментарии
     (список, выбор, добавить/резолв/удалить; поле ввода через
     edit-buffer как Story/DCC), скролл/клиппинг, читаемость шрифтов
     1.32/min 11.5; кнопки/клики работают; модалка не перехватывает ввод
     после закрытия; layout 1024×640 и 1280×800 без нулевых/перекрытий.
   - RU/EN строки (RU основная); ошибки (нет сессии/нет прав/битый
     review.ogon/лимит) в статус/лог без паники.
3. Тесты: аудит/история обновляется при host/guest событиях (in-memory
   network harness как в session.rs), комментарии add/resolve/delete/
   лимиты/ошибки без мутации, save/load OGON round-trip + JSON reject/
   atomic, UI-клики/отрисовка/scroll/1024×640/1280×800, RU/EN, session
   open/close не ломается, `cargo test --example editor` все зелёные
   (~192+).
4. Проверки: `cargo test --example editor`, `cargo check`, `rustfmt
   --edition 2021` по своим файлам; полные гейты не запускать. Без
   unwrap/expect/TODO/new allow; zero-deps; MSRV 1.70; safe Rust.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы,
команды/результаты, что видно/как проверить, риски. Без коммитов/push.
