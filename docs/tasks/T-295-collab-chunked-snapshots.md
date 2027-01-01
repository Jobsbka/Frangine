# T-295 — COOP-001d: большие снапшоты (чанки/сжатие), host-local edit/replace, 4 MiB (paid DeepSeek)

Причина: `docs/LIMITS_AUDIT.md` §0 и `docs/LOCATION_COOP_DESIGN.md`.
`collab.rs` ограничивает snapshot 48 КБ и шлёт его одним UDP-пакетом
(MAX_DATAGRAM_SIZE 65 507), `location_ops.rs` — ResetScene snapshot 48 КБ,
хотя реальная локация (102 объекта, JSON ~139 КБ, OGON легко >48 КБ)
не влезает. Плюс у `CollabHost` нет API локальных правок хоста и замены
документа (хост-редактор должен применять свои изменения и рассылать
`Commit`/новый snapshot гостям).

## Ограничения
- Файлы (только они): `3tone/rust/src/collab.rs`,
  `3tone/rust/src/location_ops.rs`. Без lib.rs/main/examples/platform_net/
  других rust/src/docs/git. Другие агенты сейчас правят rig/env/dialogue/
  dsl — не пересекается.
- Zero-deps, safe Rust, MSRV 1.70, edition 2021; production без
  `unwrap/expect/panic!/todo!/TODO/FIXME/new #[allow]/unsafe`.
- Не ломать существующие 24 теста `collab::`, 28 `location_ops::`,
  7 `platform_net::` (семантика small-snapshot и lease/preview сохраняется).

## Задача

### 1. Лимиты и чанкованный snapshot в `collab.rs`
- `MAX_SNAPSHOT_BYTES`: 48 KiB → **4 MiB** (как
  `location_ops::MAX_LOCATION_SNAPSHOT_BYTES`); `MAX_OP_BYTES` оставить
  16 KiB (интерактивные операции), preview 4 KiB; пакетный лимит UDP
  65 507 не превышать.
- Новые сообщения протокола (версию поднять, например `COLLAB_VERSION=3`;
  старые версии отклоняются `UnsupportedVersion`; строгий бинарный кодек,
  лимиты/UTF-8/overflow/trailing):
  - Одноразовый fast-path для небольших снапшотов (≤ 48 KiB) можно
    сохранить, чтобы не ломать существующие сценарии/тесты;
  - Для больших: `SnapshotBegin { transfer_id: u32, revision: Revision,
    total_len: u32, chunk_size: u16, chunk_count: u16, has_snapshot?: ... }`,
    `SnapshotChunk { transfer_id: u32, index: u16, data: Vec<u8> }`,
    `SnapshotEnd { transfer_id: u32 }`, `SnapshotNack { transfer_id: u32,
    missing: Vec<u16> }` (или эквивалент; chunk_size выбрать безопасный
    для UDP, например 8–16 KiB; chunk_count ≤ 65 535; лимит transfer_id/
    одновременных передач).
  - `Welcome`/`Snapshot`/resync для больших снапшотов переводятся на
    chunked-передачу (или Welcome без inline snapshot + transfer).
- Host:
  - при `Welcome`/`Resync`/замене документа отправляет chunked transfer
    (Begin + все Chunk + End; при NACK досылает missing; повторные NACK с
    лимитом попыток; состояние transfer'ов ограничено/очищается по
    timeout/leave/close);
  - при `SnapshotNack` валидирует transfer_id/индексы/лимиты и шлёт
    запрошенные chunks;
  - клиент собирает chunks в буфер total_len (проверка bounds/дубликатов/
    индексов/размера), по завершении валидирует `D::from_snapshot`,
    публикует `Connected`/`Resynced`/событие применения snapshot только
    после полной сборки; при пропаже/таймауте шлёт NACK/повторяет запрос
    (по `now_ms`, без `Instant`); битый/несовпадающий по размеру snapshot
    отклоняется без порчи текущего документа;
  - late join большой сцены получает полный snapshot; resync после stale
    revision тоже chunked.
- Host local APIs (нужны T-288):
  - `CollabHost::apply_local_edit(&mut self, op: &[u8], now_ms: u64) ->
    Result<Revision, CollabError>`: как `Edit` от Host-роли (speculative
    apply через `D::validate_op(op, PeerRole::Host)` + `apply`), успех →
    `revision += 1` + broadcast `Commit{author: PeerId::HOST, op}`;
    ошибка → документ/ревизия не меняются; лимиты op.
  - `CollabHost::replace_document(&mut self, document: D, now_ms: u64) ->
    Result<Revision, CollabError>` (или `replace_snapshot(&[u8])`):
    проверяет `document.snapshot()` (≤4 MiB, round-trip валиден), заменяет
    документ хоста, `revision += 1`, освобождает все lease с broadcast
    `LeaseRelease`, рассылает всем chunked snapshot нового состояния;
    клиенты применяют его как новый авторитетный snapshot (событие
    Resynced/SnapshotApplied), очищают preview/leases, продолжают работу
    с новой ревизией.
- События: `HostEvent`/`ClientEvent` для применения snapshot/ошибок
  (например Resynced/SnapshotRejected) — аддитивно к существующим.

### 2. `location_ops.rs`
- `MAX_RESET_SNAPSHOT_BYTES`: 48 KiB → 4 MiB;
  `MAX_LOCATION_OP_BYTES` поднять так, чтобы `encode`/`decode` ResetScene
  с большим (до 4 MiB) snapshot были возможны (например 4 MiB + запас;
  учесть u32-длины/overflow); при этом `CollabDocument::apply`/`Edit`
  интерактивные операции остаются ≤16 KiB (collab `MAX_OP_BYTES`).
- Тест: `LocationDocument` со сценой, чей OGON >48 KiB (сгенерировать
  детерминированно, без гигантских аллокаций: например много объектов/
  материалов/полей), `snapshot`/`from_snapshot` работают; ResetScene
  encode/decode/apply с большим snapshot; `CollabHost::new` с большим
  документом; существующие границы адаптивны к константам.

### 3. Тесты
- Chunked snapshot: `InMemoryNetwork` host+2 clients с документом >
  48 KiB (например ~128–300 KiB детерминированного содержимого):
  join/Welcome, late join, resync, replace_document, все сходятся к
  одинаковому snapshot/ревизии; lease/preview после replace очищаются.
- Потеря/дубли/переупорядочивание chunk-пакетов (тестовый lossy-транспорт
  в `#[cfg(test)]` или точечный drop в InMemoryNetwork): NACK/повторная
  досылка, в итоге сборка успешна; таймаут/битый chunk/чужие индексы не
  паникуют и не портят документ; лимиты transfer/chunk/размер.
- `apply_local_edit`: Host-локальная операция применяется, broadcast
  Commit гостям, ревизия/документ совпадают; ошибка не мутирует; гостевой
  `Edit` с большой/неверной ревизией после локальной — stale/resync.
- `replace_document`: Host заменяет сцену, гости получают chunked snapshot,
  leases сняты, последующие Edit идут от новой ревизии; guest не может
  инициировать replace (только через Edit/ResetScene и validate_op).
- Детерминизм, без `Instant`; benchmark-smoke без времени.
- Проверки: `cargo test --lib collab::`, `location_ops::`, `platform_net::`,
  `cargo check`, `cargo clippy --all-targets -- -D warnings` (0 ошибок в
  ваших файлах; внешние игнорируй/сообщи), `cargo
  +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `RUSTDOCFLAGS='-D
  warnings' cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без
  мусора/отчётов в repo.
