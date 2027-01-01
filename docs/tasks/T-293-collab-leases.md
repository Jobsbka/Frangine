# T-293 — COOP-001c: lease/preview в `collab.rs` + тесты host-only T-292 (paid DeepSeek)

Причина: `docs/LOCATION_COOP_DESIGN.md`: для кооперативного возведения
локации нужны аренда объекта на время drag (чтобы двое не тянули один
объект) и live-preview движения без записи в ревизии/историю. Сейчас
`collab.rs` умеет только ревизионные `Edit -> Commit/Reject`, presence и
heartbeat. T-292 уже добавил `CollabDocument::validate_op` + host-gate и
`LocationDocument::validate_op` (восстановлено владельцем из снимков
OpenCode после инцидента T-292), но тесты T-292 не сохранились.

## Ограничения
- Файлы (только они): `3tone/rust/src/collab.rs`,
  `3tone/rust/src/location_ops.rs` (тесты T-292). Без lib.rs/main/editor/
  platform_net/docs/git.
- Zero-deps, safe Rust, MSRV 1.70, edition 2021; production без
  `unwrap/expect/panic!/todo!/TODO/FIXME/new #[allow]/unsafe`.
- Не ломать существующие 12 тестов `collab::` и 23 теста `location_ops::`,
  публичные контракты/поведение T-285/T-287/T-292.

## Задача

### 1. Lease (аренда объекта) в протоколе `collab.rs`
- Ключ аренды `key: String` (например id объекта локации; лимит длины/UTF-8,
  без NUL; лимит числа одновременных аренд, например 64).
- Сообщения протокола (строгий бинарный формат в стиле существующего,
  новые `kind`, версия протокола — поднять/обновить согласованно, чтобы
  старые пакеты отклонялись `UnsupportedVersion`, если это принято в
  текущем коде; без JSON):
  - `LeaseRequest { key, ttl_ms }` (клиент → хост; повторный запрос тем же
    владельцем = продление);
  - `LeaseGranted { key, holder: PeerId, ttl_ms }` (хост → все peer'ам +
    host event; при первом запросе и при смене владельца; клиент-запросчик
    тоже получает);
  - `LeaseDenied { key, holder: PeerId }` (хост → запросчику, если аренда
    жива у другого peer'а);
  - `LeaseRelease { key }` (владелец → хост; хост → все + host event; при
    истечении TTL/leave/timeout — также broadcast release);
  - `Preview { key, seq: u32, payload: Vec<u8> }` (владелец аренды → хост →
    остальным peer'ам, **не** ревизионное, **не** пишется в snapshot/Commit,
    лимит payload например 4096 байт; payload — непрозрачные байты,
    например encoded `LocationOp`/transform).
- Host:
  - хранит `leases: BTreeMap<String, Lease { holder: PeerId, expires_at_ms: u64 }>` для гостей и локального хоста (`PeerId::HOST`);
  - `acquire_local_lease(&mut self, key, ttl_ms, now_ms) -> Result<LeaseOutcome, CollabError>` (или эквивалент) для действий самого хоста;
  - `release_local_lease(&mut self, key, now_ms) -> Result<bool, CollabError>`;
  - `leases(&self, now_ms) -> Vec<LeaseInfo>` (без просроченных);
  - `send_local_preview(&mut self, key, seq, payload, now_ms) -> Result<(), CollabError>` (host → всем гостям как `Preview` с from=HOST);
  - `poll(now_ms)`: истечение аренд → удалить, broadcast `LeaseRelease` (или `LeaseExpired`, единообразно), events; обработка `LeaseRequest` (проверка known peer/role Editor|Host, ttl clamp/лимиты, key валиден; если свободна/истекла/та же — grant/refresh и broadcast; если занята другим — Denied только запросчику); `LeaseRelease` — только владелец (иначе Denied/Ignore без мутации); `Preview` — только если sender = текущий владелец живой аренды (иначе игнор/Reject без релея), relay всем остальным (кроме отправителя) + HostEvent::Preview; удаление аренд при Leave/timeout/close; лимит аренд/preview payload/seq/частота.
  - `Welcome`/late join: новый peer должен узнать активные аренды (например, `Welcome`/`Peers` дополняется списком активных lease или после Welcome хост рассылает `LeaseGranted`; главное — клиент после join видит актуальные блокировки).
- Client:
  - `request_lease(&mut self, key, ttl_ms, now_ms)`, `release_lease(&mut self, key, now_ms)`, `send_preview(&mut self, key, seq, payload)` (отправка на хост); состояние/события `ClientEvent::LeaseGranted/LeaseDenied/LeaseReleased/Preview`; методы `lease_holder(&self, key)`, `leases(&self)`; при disconnect/clear сбрасывать; при `Commit` не трогать аренды; истечение на клиенте — по Host `LeaseRelease` (или локальный таймер not needed if host broadcasts).
  - HostEvent::LeaseGranted/LeaseDenied/LeaseReleased/Preview для UI редактора.
- Совместимость: revision/snapshot меняются только от `Edit/Commit`; Preview/Lease **не** входят в snapshot, не увеличивают revision, не сохраняются; существующие сценарии T-285 работают.

### 2. Тесты T-292 (host-only enforcement)
Добавить в `location_ops.rs` (или `collab.rs`) тесты:
- forged Editor/Viewer `ResetScene` через `CollabHost` отклоняется (`PermissionDenied`/Rejected), ревизия/snapshot не меняются, Commit не рассылается;
- Host `ResetScene` применяется (через `LocationDocument::apply_op` или host-путь);
- non-host-only `SetTransform` от Editor проходит;
- битый/невалидный op отклоняется до мутации;
- `validate_op` детерминирован/не мутирует.

### 3. Тесты lease/preview (детерминированные, `InMemoryNetwork`, без `Instant`)
- два клиента и host: lease одного объекта разными peer'ами (grant/deny), параллельные lease разных ключей проходят;
- продление (renew) до истечения и истечение по `now_ms` → авто-релиз и broadcast;
- `LeaseRelease` владельцем; чужой release отклоняется/игнорируется без снятия;
- late join получает активные аренды; leave/timeout освобождает;
- Preview: relay только от владельца живой аренды, не владельцу не релеится, не меняет revision/snapshot/Commit, лимит payload/seq, host local preview приходит всем;
- host local lease конкурирует с гостевым;
- лимиты аренд/ключей/ttl/размеров, битые пакеты не паникуют;
- существующие 12+23 теста проходят; benchmark-smoke без `Instant`.
- Проверки: `cargo test --lib collab::`, `cargo test --lib location_ops::`,
  `cargo test --lib platform_net::`, `cargo check`, `cargo clippy
  --all-targets -- -D warnings` (0 ошибок в ваших файлах; внешние
  игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
  --all-targets`, `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt.
  Отчёт по Agents.md; без мусора/отчётов в репозитории.
