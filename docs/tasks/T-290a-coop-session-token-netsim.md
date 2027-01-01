# T-290a — COOP-004a: session token/invite + rate-limit/audit + net_sim delay/loss/jitter для collab (paid DeepSeek)

Контекст: LAN-кооп локации закоммичен (`68e1372`, editor 158 tests,
collab 37, location_ops 31, platform_net 7). По `LOCATION_COOP_DESIGN.md`
§4.1 и сетевой концепции (T-111/NET-003/004, `NetIdea`) осталось:
сессионная идентичность (не привязка к IP), защита LAN-сессии и проверка
устойчивости к задержкам/потерям/джиттеру на нашем же `net_sim`.

## Ограничения
- Файлы (только они): `3tone/rust/src/collab.rs`,
  `3tone/rust/src/net_sim.rs` (только если нужны additive helper'ы),
  `3tone/examples/editor/session.rs` (только additive session-token
  прокидывание в `SessionState`/`--session-token`, без UI-лома),
  `3tone/rust/src/platform_net.rs` (только если нужен additive helper для
  токена/rate-limit; без ломки тестов). Без lib.rs/main.rs/model.rs/app.rs/
  lang.rs/других rust/src/docs/git (T-294c/SpeechStory UI и T-305a HSA
  активны на других файлах).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/FIXME/new allow/unsafe` (FFI/unsafe только
  platform_net).

## Задача
1. **Session token / invite (host-issued, не привязка к IP)**:
   - в `CollabHost`/`CollabClient`/`CollabHostConfig`/`CollabClientConfig`
     аддитивно: опциональный session token (например 16 байт/hex-строка,
     генерируется хостом детерминированно из seed/config или задаётся;
     hello/join должен предъявить токен; неверный/отсутствующий токен при
     включённом требовании → typed reject без подключения;
   - приглашение строкой/форматом (например `3TONE-<base32/hex>` или
     `host:port#token`), helper'ы parse/format с валидацией/лимитами;
   - обратная совместимость: если токен не сконфигурирован — поведение как
     раньше (существующие 37 collab-тестов должны проходить без изменений
     или с минимальной явной адаптацией, если тесты создают конфиг).
2. **Rate-limit / audit (LAN threat-model)**:
   - ограничение частоты входящих сообщений на peer (token bucket:
     configurable messages/sec burst, e.g. 256/64; при превышении —
     drop + счётчик/typed audit event; никаких паник/аллокаций в hot loop
     сверх лимитов), защита от флуда Join/Edit/Lease/Preview/Snapshot
     запросами; существующие лимиты размеров/буферов сохранить;
   - счётчики/структура аудита (dropped_invalid, dropped_rate_limited,
     dropped_unknown_peer, rejected_token и т.п.) доступная владельцу/тестам;
   - ограничение pending-запросов/lease на peer (если ещё не покрыто) —
     additive.
3. **net_sim delay/loss/jitter для collab**:
   - обёртка транспорта `NetSim`/эквивалент (из `net_sim.rs`) над
     `InMemoryNetwork`/`Transport` для collab: задержка, потери%, джиттер,
     dup/reorder (детерминированный seed); тесты: join+snapshot+edit+commit
     при 5–15% loss и 30–120 мс задержке/джиттере доходят/reconnect
     (bounded по количеству шагов симулятора, без реального времени),
     детерминизм теста, lease/preview/commit переживают потери через
     retry/NACK существующего механизма; производительность/лимиты.
4. Тесты: все новые функции (token accept/reject/parse/format/roundtrip/
   limit; rate-limit burst/drop/audit/typed; net_sim сценарии; интеграция
   host+client через lossy transport; детерминизм; существующие collab/
   location_ops/platform_net/editor session тесты). Проверки:
   `cargo test --lib collab::`, `location_ops::`, `net_sim::`,
   `platform_net::`, `cargo test --example editor`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние T-294c/T-305a игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`, `cargo doc --no-deps`,
   rustfmt. Отчёт по Agents.md с результатами/числом тестов/рисками; без
   мусора/отчётов в repo.
