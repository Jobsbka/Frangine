# T-285 — SESSION-001: онлайн-сессия редактора (локальный MVP)

Причина: CJM-ревизия 01.01.2027 показала, что редактор однопользовательский и
завязан на `%TEMP%`; в движке уже есть транспорт/сессии (`net.rs`:
`NetTransport`, `InMemoryNetwork`, `InMemoryTransport`) и OGON. Нужен
первый production-grade движок совместной онлайн-сессии (пока локально,
без привязки к UI редактора), чтобы затем подключить его к EditorModel.

## Ограничения
- Файлы (только они): новый `3tone/rust/src/collab.rs`,
  `3tone/rust/src/lib.rs` (только `pub mod collab;` + doc-строка).
  Без `main.rs`, `examples/editor`, прочих `rust/src`-файлов, docs, git.
- Zero-deps, safe Rust, MSRV 1.70, edition 2021; production без
  `unwrap/expect/panic!/todo!/unimplemented!/TODO/FIXME/new #[allow]/unsafe`.
- Другие агенты могут временно ломать test-target в `ga_backend/lower.rs` —
  если общая сборка заблокирована чужим файлом, сообщи в отчёте (не чини
  чужое); мусор в репозитории не оставлять.

## Задача
Реализовать transport-agnostic ядро совместной сессии документа поверх
`crate::net::{NetTransport, InMemoryNetwork, NetError}` (без игровой логики
`HostSession`/`GuestSession`):

1. **Модель/контракт**:
   - `PeerId(u32)`, `Revision(u64)`, `PeerRole { Host, Editor, Viewer }`,
     `PeerPresence { workspace: String, selection: Vec<String> }`,
     `CollabDocument` trait (`apply(&mut self, op: &[u8]) -> Result<(), String>`,
     `snapshot(&self) -> Vec<u8>`, `from_snapshot(bytes: &[u8]) -> Result<Self, String>`
     или эквивалент) — документ задаёт вызывающий код (тесты: модель
     проекта/счётчик/OGON-текст); движок сессии не знает доменных типов;
   - `CollabError` (RU `Display` + `Error`), typed ошибки протокола/лимитов
     (битый пакет, неизвестный peer, нет прав, устаревшая ревизия, отказ
     документа, лимит peers/op/размера, таймаут/не подключён);
   - собственный строгий бинарный формат пакетов (магический заголовок,
     версия, тип, длина, little-endian; лимиты размера; защита от
     переполнений/коротких пакетов; без JSON-в-сети).
2. **Протокол host-authoritative**:
   - `Hello { name } / Welcome { peer_id, role, revision, snapshot }`;
   - `Presence { workspace, selection }` (broadcast другим peer'ам);
   - `Edit { base_revision, op }` → host проверяет роль (Viewer → отказ),
     `base_revision == current` (иначе `Reject` + актуальный snapshot/Resync),
     применяет `op` к документу (ошибка → `Reject`, ревизия не меняется,
     частичных мутаций нет), при успехе `revision += 1` и broadcast
     `Commit { revision, author, op }`;
   - late join получает `Welcome` с актуальным snapshot; reconnect/resync:
     клиент при разрыве ревизий запрашивает snapshot (`ResyncRequest` →
     `Snapshot`/`Welcome`), затем продолжает;
   - `Leave`/disconnect, лимит peers (например 16), лимит размера op,
     детерминированный порядок обхода peer'ов (BTreeMap), счётчики/статистика;
   - минимальный heartbeat/timeout по `now_ms` (инъекция времени в `poll/advance`,
     без `Instant`/системных часов в тестах) — хотя бы для очистки мёртвых
     peer'ов/обнаружения таймаута.
3. **API**:
   - `CollabHost<T: NetTransport, D: CollabDocument>`:
     `new`, `local_addr`, `revision`, `snapshot`, `peers`, `role_of`,
     `poll(&mut self, now_ms) -> Result<Vec<HostEvent>, CollabError>` или
     эквивалент, `set_presence`, `close`;
   - `CollabClient<T: NetTransport, D: CollabDocument>`:
     `connect`/`new` (адрес хоста + имя), `poll/advance(now_ms)`,
     `send_edit(op)`, `send_presence`, `request_resync`, `role`, `revision`,
     `snapshot`, `peers`, события (`Connected`, `PeerJoined`, `PeerLeft`,
     `Presence`, `Committed`, `Rejected`, `Resynced`, `Disconnected`);
   - всё документировано (публичные контракты/инварианты/лимиты/ошибки).
4. **Тесты (детерминированные, `InMemoryNetwork`)**:
   - host + 2 клиента (Editor и Viewer): join/late join, snapshot sync,
     Edit→Commit применяется у всех, ревизии/снапшоты совпадают;
   - Viewer edit → `PermissionDenied`/Reject, ревизия не меняется;
   - stale `base_revision` → Reject + Resync актуального snapshot;
   - reducer отклоняет op → Reject, документ/ревизия без частичных мутаций;
   - presence broadcast, leave/disconnect, лимит peers/op, битые/короткие
     пакеты не паникуют, неизвестный peer;
   - resync после искусственного пропуска/разрыва; reconnect;
   - heartbeat/timeout по инъецированному `now_ms`; детерминизм (два прогона
     одинаковых сценариев дают одинаковые snapshot/ревизии/события);
     benchmark-smoke без `Instant`.
5. **Проверки**: `cargo test --lib collab::`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние игнорируй/сообщи), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt
   по своим файлам. Отчёт по Agents.md с фактическими результатами/числом
   тестов; без md-отчётов и мусора в репозитории.
