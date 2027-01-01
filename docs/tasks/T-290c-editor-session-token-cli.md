# T-290c — COOP-004c: проброс session token/invite в editor CLI/UI

Контекст: T-290a добавил в `collab.rs`/`session.rs` `SessionToken`/
`SessionInvite` (`host:port#token`), `SessionState::start_host_udp_with_token`
и join с токеном, но `examples/editor/main.rs`/`model.rs` CLI ещё не умеют
`--session-token` и invite-строку. Живой LAN-тест 02.01 прошёл без токена.

## Файлы (только эти)
- `3tone/examples/editor/main.rs`
- `3tone/examples/editor/model.rs`
- `3tone/examples/editor/session.rs`
- `3tone/examples/editor/lang.rs`
- `3tone/examples/editor/app.rs` (только минимальное отображение invite/токена
  в панели LAN-сессии, если не ломает layout-тесты)
Без правок `rust/src/**`, других examples, docs, git.

## Задача
1. CLI `main.rs`:
   - `--session-token <32-hex>` и `--session-token=<32-hex>`: валидация через
     `SessionToken` (`parse::<SessionToken>()`), typed/понятная RU ошибка при
     неверном/повторном значении (exit non-zero как остальные ошибки CLI).
   - `--session-join` принимает как `host:port`, так и invite-строку
     `host:port#token` (`SessionInvite::parse`): при invite токен извлекается
     и передаётся в join; конфликт `--session-join host:port#tok` +
     `--session-token other` → понятная ошибка.
   - Host с `--session-token` требует токен от гостей; guest с токеном
     предъявляет его. Без токена поведение прежнее (обратная совместимость).
   - `SessionArgs` расширяется аддитивно (token/invite), тесты парсинга в
     `main.rs`/`session.rs` (валидный/невалидный токен, дубль, invite, конфликт).
2. `model.rs`:
   - `apply_session_args` использует токен для host/join; `start_host_session_named`
     (или additive `..._with_token`) и `join_session` (или additive
     `join_session_with_token`) прокидывают `Option<SessionToken>` в
     `SessionState::start_host_udp_with_token`/join.
   - Интерактивный UI host/guest по-прежнему работает без токена по умолчанию
     (не ломать one-click LAN); если сессия запущена с токеном — сохранить/
     показать invite-строку (`SessionInvite::new(host_addr, token)`) в
     лог/панель сессии, но без обязательного нового поля ввода.
   - Тесты: host+guest через in-memory transport с токеном (гость без токена
     отклоняется, с токеном подключается и синхронизирует сцену), legacy без
     токена, повторный запуск/stop.
3. Lang: новые строки RU/EN для ошибок/подсказок (RU основная, EN вторая).
4. Проверки: `cargo test --example editor`, точечно `--bin`/`main` тесты,
   `cargo test --lib collab::` (не трогая lib), `cargo check`,
   `rustfmt --edition 2021` по своим файлам. Полные гейты не запускать.
   production-grade: без unwrap/expect/panic/TODO в коде (кроме тестов),
   MSRV 1.70, zero-deps.

## Отчёт
По Agents.md: Получено/Возвращено GMT+3, длительность, статус, файлы, что
сделано, фактические команды/результаты, риски. Без коммитов/push.
