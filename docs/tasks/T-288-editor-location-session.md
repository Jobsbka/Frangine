# T-288 — COOP-002: LAN-сессия локации в редакторе (paid DeepSeek)

Цель: два редактора на разных машинах в LAN одновременно редактируют одну
локацию: host-authoritative сессия через `collab.rs` (v3, чанкованные
снапшоты, lease/preview), операции через `location_ops.rs`, реальный
транспорт `platform_net::UdpSocket`, присутствие/выбор, автосохранение
хостом. UI/presence-полировка и двухмашинная приёмка — T-289.

## Ограничения
- Файлы (только они): `3tone/examples/editor/model.rs`,
  `3tone/examples/editor/app.rs`, `3tone/examples/editor/lang.rs`,
  `3tone/examples/editor/main.rs`, новый `3tone/examples/editor/session.rs`
  (и `mod session;` в main.rs). Без `3tone/rust/src/**`, docs, git,
  `location_scene.rs`/`command_history.rs` (их правит T-298 — начинать
  после её завершения).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic!/todo!/TODO/FIXME/new #[allow]/unsafe`.
- Не ломать существующие 132+ теста `cargo test --example editor`;
  JSON-совместимость (T-302) не добавлять — только OGON/сессия.

## Задача

### 1. Транспорт и жизненный цикл сессии (`examples/editor/session.rs`)
- Абстракция `SessionTransport` (enum/wrapper, реализующий
  `threetone::net::NetTransport`): `Udp(platform_net::UdpSocket)` для
  реального LAN и `Memory(InMemoryTransport)` для детерминированных тестов
  редактора.
- Хост: bind `0.0.0.0:<port>` (по умолчанию 47800), `CollabHost<..., LocationDocument>`
  с `CollabHostConfig::default()`; после старта получить
  `platform_net::local_ipv4_addresses()` и залогировать/показать
  «Хост: LAN IP:47800, ревизия N»; ошибки bind/конфига — локализованные
  RU/EN, без паники.
- Гость: bind `0.0.0.0:0`, `CollabClient::connect(socket, host_addr, ...)`
  (имя участника из `--session-name`/дефолт); адрес `host:port`.
- Аргументы `examples/editor/main.rs`:
  `--session-host [port]` (порт опционально, дефолт 47800),
  `--session-join <ip:port>`, `--session-name <имя>`; взаимоисключение
  host/join — понятная ошибка; проброс в `EditorApp::new`/`EditorModel`.
  Без аргументов — обычный локальный редактор (поведение T-222/T-286).
- Poll каждый кадр с монотонным `now_ms` (elapsed от старта, без новых
  зависимостей); обработка событий `HostEvent`/`ClientEvent`: Connected/
  Resynced/Committed/Rejected/LeaseGranted/LeaseDenied/LeaseReleased/
  Preview/DocumentReplaced/SnapshotRejected/PeerLeft/Disconnected.
- Завершение сессии (`stop_session`/`close`) и ошибки — в консоль/статус,
  не роняют редактор.

### 2. Синхронизация сцены (`EditorModel`)
- При `Connected`/`Resynced`/`DocumentReplaced`: взять канонический
  `LocationDocument`/сцену из `CollabClient::document()` (или из snapshot
  события) и заменить `model.location.scene` (и сбросить несовместимый
  выбор/drag/preview/историю сессии; сохранить локальные настройки/
  раскладку/язык/тему); продемонстрировать/переключить workspace
  «Локация» при подключении гостя (или оставить текущий, но сцена
  доступна в World/Location).
- Presence: отправлять `PeerPresence { workspace, selection }` при
  изменении выбора/workspace (throttle ~10 Гц); хранить пиров/их presence;
  в Outliner/вьюпорте подсвечивать выбор других peer'ов цветом/подписью
  имени (минимально: цветные рамки выбранных объектов + имя в статус-баре/
  overlay; полная полировка — T-289). В статус-баре: роль (хост/клиент),
  участники, ревизия, адрес/порт/LAN IP для хоста, статус/rtt для гостя.
- Локальные правки локации в сессии:
  - **Lease**: ключ = id объекта (`object:<id>` или id; ≤128 байт, без
    NUL). При начале drag/изменения выбранного объекта:
    - если объект занят другим живым lease — блокировать действие,
      статус «объект занят <peer>» (без частичной мутации);
    - хост: `host.acquire_local_lease(key, ttl, now)`; гость:
      `client.request_lease(key, ttl)`; TTL ~2 с, продлевать при drag;
    - до подтверждения lease гость работает оптимистично локально; при
      `LeaseDenied` — отменить/откатить локальный drag (вернуть сцену к
      каноническому состоянию) и сообщить; при прекращении drag
      освободить lease (`release_local_lease`/`release_lease`).
  - **Preview**: во время drag отправлять throttled (~20–30 Гц) preview
    с encoded `LocationOp::SetTransform` (или облегчённым payload ≤4096
    байт) через host/guest API; удалённые preview применять к
    отображаемой сцене без записи в историю/dirty; при LeaseReleased/
    Commit/DocumentReplaced/expire очищать preview и восстанавливать
    каноническое состояние; не давать preview «залипать».
  - **Commit**: на отпускании/шаге Inspector/Location-панели
    сформировать `LocationOp` (`SetTransform` с мотором+scale,
    `SetObjectConfig` для scale/moss/glow/variant, `SetLayer` при
    необходимости) и применить: хост — `host.apply_local_edit(&op, now)`
    (документ хоста меняется, Commit рассылается гостям), гость —
    `client.send_edit(&op, now)`. Локальная `CommandHistory` записывает
    действие как раньше (для локального undo); при ошибке/Rejected —
    откат к канонической сцене и сообщение.
  - **Undo/Redo в сессии**: глобальные snapshot-undo/redo истории в
    режиме сессии отключить (или четко ограничить) и реализовать «свою»
    отмену: стек своих `LocationOp` + inverse (использовать
    `location_ops::invert`/`apply_with_inverse` или хранить пары
    before/after op) с отправкой inverse-op через сессию (хост —
    `apply_local_edit`, гость — `send_edit`); при отказе (объект удалён/
    конфликт) — сообщение и resync. Redo — повтор прямого op. Минимум:
    для transform/config/scale; тесты.
  - **Генерация/пресет/seed** (`location_generate`/`cycle_preset`/
    `nudge_seed`): в активной сессии разрешены **только хосту**; у гостя
    кнопки/методы возвращают локализованное сообщение «доступно только
    хосту» без мутации. Хост после генерации: нормализовать/клонировать
    сцену, вызвать `host.replace_document(LocationDocument::new(scene), now)`
    (рассылает chunked snapshot, снимает lease, повышает ревизию), очистить
    локальные preview/выбор, записать в историю/автосейв.
  - **Автосохранение**: хост после каждого успешного Commit/замены
    документа помечает сцену грязной и с debounce ~1.5–2 с (по `now_ms`)
    атомарно пишет `scenes/location.native.ogon` через существующий
    механизм Location save (без блокировки/без паники; ошибка — в
    консоль/статус); ручной Save также пишет; гостю показывать, что
    сохранение выполняет хост (гость может Save As копию через T-286).
    Автосейв не должен срабатывать на preview/чужой transient.
- Состояние сессии в модели: `Option<SessionState>` с Host/Client,
  peers/presence/previews/leases/own undo stack/last autosave; при
  `stop_session` — закрыть сессию, очистить previews/lease, оставить
  сцену в редакторе как есть.

### 3. UI (минимально для T-288; полировка T-289)
- Пункты/кнопки: в меню Project/Команды — «Сессия: создать (LAN)»,
  «Сессия: остановить»; для гостя — запуск через `--session-join` (и/или
  кнопка «Подключиться…» с сохранением адреса в поле, если просто
  реализуемо без нового text-input движка — иначе только arg + показ
  статуса; описать в отчёте). Статус-бар: роль/пиры/rev/адрес.
- Вьюпорт/Outliner: рамки выбора пиров цветом/именем; статус занятого
  объекта при попытке drag; сообщения об ошибках сессии в Консоли.
- Кнопки генерации/пресета/seed у гостя disabled/подсказка «только хост».
- Локализация всех новых строк RU/EN в `lang.rs` (без mojibake).

### 4. Тесты
- Headless-тесты в `session.rs`/`model.rs` на `InMemoryNetwork`:
  - host + guest `EditorModel` (или Session + LocationDocument): join →
    Welcome snapshot (сцена совпадает), выбор/presence синхронизируются;
  - гость двигает объект (lease grant → commit) → сцена хоста обновляется
    и приходит второму гостю; хост двигает объект (`apply_local_edit` →
    Commit) → гости видят; параллельные разные объекты сходятся;
  - lease: попытка второго гостя взять тот же объект → deny, его drag
    отменяется без порчи сцены; lease освобождается на release/expire;
  - host-only генерация: у гостя отклоняется/disabled без мутации; хост
    `replace_document` → гости получают snapshot, lease/preview очищены,
    следующие правки идут от новой ревизии;
  - stale/Rejected → resync/откат к канонической сцене;
  - собственный undo/redo инверсной операцией (transform/config) в
    сессии; глобальная история не ломает чужие изменения;
  - autosave: после commit/debounce temp-файл
    `scenes/location.native.ogon` содержит актуальную сцену (temp-проект
    через T-286 API, уборка);
  - reconnect/повторный join/Welcome после обрыва; детерминизм (без
    `Instant` в assert'ах), benchmark-smoke без времени.
- `cargo test --example editor` — существующие 132+ и новые тесты passed.
- Проверки: `cargo test --example editor`, `cargo check`,
  `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
  внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
  --all-targets`, `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`,
  rustfmt по своим файлам. Отчёт по Agents.md; без мусора/отчётов в repo.
