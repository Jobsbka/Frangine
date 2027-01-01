# T-287 — COOP-001: `location_ops.rs` — операции локации для co-op сессии (paid DeepSeek)

Причина: `docs/LOCATION_COOP_DESIGN.md`; T-285 дал универсальный
`collab.rs` (`CollabDocument`, host-authoritative `Edit -> Commit/Reject`,
ревизии, presence, resync). Для онлайн-редактирования локации нужен
типизированный слой операций над `NativeScene`.

## Ограничения
- Файлы (только они): новый `3tone/rust/src/location_ops.rs`,
  `3tone/rust/src/lib.rs` (только `pub mod location_ops;` + doc-строка).
  Без `main.rs`, `examples/editor`, `collab.rs`, `native_scene.rs`, docs, git.
- Другая задача (T-291) правит только `platform_net.rs` — не пересекается.
- Zero-deps, safe Rust, MSRV 1.70, edition 2021; production без
  `unwrap/expect/panic!/todo!/TODO/FIXME/new #[allow]/unsafe`.

## Задача
1. **`LocationOp`** (публичный enum, все варианты документированы):
   - `SetTransform { object_id: String, transform: <тип NativeScene для
     мотора/масштаба> }` — позиция/поворот/равномерный масштаб объекта
     (использовать реальные типы `NativeScene`, см. `native_scene.rs`:
     `NativeObject`, `Motor`/`ObjectTransform`/`KitParams` — не выдумывать
     дубликаты; допустим `SetObjectMotor { object_id, motor }` +
     `SetObjectScale { object_id, scale }` или единый `SetTransform`, если
     типы уже есть);
   - `SetObjectConfig { object_id, scale?, moss?, glow?, variant? }` —
     параметры, доступные в Location-панели (ровно те поля, что есть в
     `NativeScene`; неизменённые = `None`; хотя бы одно поле задано);
   - `CreateObject { object: NativeObject, client_ref: u32? }` — добавить
     объект (валидировать уникальность id, лимиты, конечность; id должен
     быть задан клиентом/хостом по контракту; для MVP можно принимать
     готовый `NativeObject` с уникальным id);
   - `DeleteObject { object_id: String }`;
   - `SetSceneMeta { name: Option<String>, seed: Option<u64> }`;
   - `ResetScene { reason: ResetReason, snapshot: Vec<u8>? }` — host-only
     полная замена сцены (генерация/пресет/seed): либо вариант несёт
     готовую `NativeScene`/OGON-снимок, либо `LocationDocument` применяет
     его отдельным API; важно: операция должна быть детерминированной и
     валидируемой, гость не может её инициировать (проверка роли — на
     уровне сессии/редактора; в `LocationOp` можно иметь признак
     `is_host_only()`).
   - `SetObjectVisible`/`SetObjectLayer` — только если соответствующие поля
     реально есть в `NativeScene`; иначе не добавлять.
   - `is_host_only(&self) -> bool` (ResetScene true, остальные false).
2. **Кодек**: канонический детерминированный `encode(&LocationOp) ->
   Result<Vec<u8>, LocationOpError>` / `decode(&[u8]) -> Result<LocationOp,
   LocationOpError>` (строгий бинарный формат с magic/version/length/LE или
   OGON-документ с фиксированной схемой; без JSON-строк; лимиты размера
   op/id/строк/чисел; защита от переполнений/NaN/Inf/мусорных хвостов).
3. **Применение/валидация**: `apply_to_scene(scene: &mut NativeScene, op:
   &LocationOp) -> Result<OpEffect, LocationOpError>`:
   - проверка существования/уникальности id, конечности f32 (NaN/Inf
     запрещены), лимитов (`MAX_OBJECTS`, длины id/name), допустимых
     диапазонов scale/moss/glow/variant (по контрактам `NativeScene`);
   - транзакционность: любая ошибка не оставляет частичных мутаций
     (сначала валидация/копия, потом commit);
   - `OpEffect` (например, `Changed`, `Created`, `Deleted`, `Reset`) или
     эквивалент для логов/UI;
   - `invert(&LocationOp, before_scene?) -> Result<LocationOp, ...>` или
     `inverse_from_effect` для локального undo своих операций: для
     SetTransform/Config нужен противоположный op (возвращать прежнее
     значение из сцены до применения — API `apply_with_inverse` или
     `invert` с текущим состоянием); задокументировать контракт.
4. **`LocationDocument`**: обёртка `{ scene: NativeScene, revision? }` (или
   просто сцена) с `new(scene)`, `scene(&self) -> &NativeScene`,
   `into_scene(self) -> NativeScene`, реализующая
   `crate::collab::CollabDocument`:
   - `apply(op_bytes)`: `decode` + `apply_to_scene`, при ошибке возвращает
     `Err(String)` без частичных мутаций;
   - `snapshot`: канонический OGON `NativeScene::to_ogon_string()`
     (детерминированно, UTF-8 bytes);
   - `from_snapshot`: `NativeScene::from_ogon_str` с валидацией.
5. **Ошибки**: `LocationOpError` (`Clone, Debug, PartialEq`, `Display` на
   русском + `std::error::Error`), конверсии из `OgonError`/ошибок
   `NativeScene` при необходимости; RU-сообщения без mojibake.
6. **Тесты (детерминированные)**:
   - encode/decode round-trip всех вариантов, каноничность/детерминизм,
     отказы на битых/коротких/лишних/oversized/NaN/Inf;
   - `apply_to_scene` на сцене с объектами: transform (мотор+scale),
     config-поля, create/delete, meta, reset; проверка реальных значений
     `NativeScene`, отсутствие частичных мутаций при ошибках (сравнение
     сцены до/после через OGON snapshot);
   - inverse/undo для transform/config (после apply + inverse сцена равна
     исходной);
   - `LocationDocument` как `CollabDocument`: snapshot/from_snapshot
     round-trip; `collab` host+client с `LocationDocument` на
     `InMemoryNetwork`: transform-ops сходятся у всех, stale/ошибочный op
     не мутирует сцену; host-only ResetScene отклоняется для гостя на
     уровне сессии (если проверяется) или через `is_host_only`;
   - лимиты/границы/дубликаты id; benchmark-smoke без `Instant`.
7. **Проверки**: `cargo test --lib location_ops::`, `cargo test --lib
   collab::`, `cargo check`, `cargo clippy --all-targets -- -D warnings`
   (в ваших файлах 0 ошибок; внешние игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt. Отчёт по
   Agents.md; без мусора/отчётов в репозитории.

## T-292 — COOP-001b: role-aware проверка host-only операций в `collab.rs` (free `opencode/iceman-free`)

Файлы (только они): `3tone/rust/src/collab.rs`,
`3tone/rust/src/location_ops.rs` (без lib.rs/main/editor/platform_net/docs/git).
Причина: ревью T-287 выявило, что `CollabDocument::apply` не получает роль
автора, поэтому подделанный гостем `ResetScene` (host-only) не отсекается на
хосте до применения. Нужно закрыть дыру на уровне движка сессии:

1. В `CollabDocument` добавить аддитивный метод с дефолтом (не ломать
   существующие реализации/тесты):
   `fn validate_op(&self, op: &[u8], role: PeerRole) -> Result<(), String> { let _ = (op, role); Ok(()) }`
   (или эквивалент с typed ошибкой), и вызывать его в `CollabHost` для
   каждого входящего `Edit` ДО `apply`/speculative apply;
   - при отказе: `Reject` с понятным кодом/причиной (PermissionDenied или
     Rejected), ревизия и документ не меняются, автор получает отказ;
   - `LocationDocument::validate_op` декодирует `LocationOp` и проверяет
     `ensure_role_allowed(role)` (ResetScene — только Host; Editor/Viewer
     получают отказ; невалидный op тоже отклоняется); `apply` остаётся
     полной проверкой.
2. Тесты (`collab.rs`/`location_ops.rs`):
   - существующие 12+23 теста проходят без изменений поведения;
   - подделанный гость (Editor/Viewer) шлёт `ResetScene` — хост отклоняет,
     ревизия/сцена не меняются, остальные клиенты ничего не получают;
   - Host/Editor не-host-only op проходят; Host `ResetScene` применяется;
   - невалидный/битый op отклоняется до мутации; детерминизм; без
     `Instant`/времени.
3. Проверки: `cargo test --lib collab::`, `cargo test --lib location_ops::`,
   `cargo check`, `cargo clippy --all-targets -- -D warnings` (0 ошибок в
   ваших файлах; внешние `platform_net.rs` игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `RUSTDOCFLAGS='-D
   warnings' cargo doc --no-deps`, rustfmt. Production без
   unwrap/expect/panic/TODO/new allow/unsafe; отчёт по Agents.md.
