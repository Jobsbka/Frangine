# T-291 — LAN-001: LAN IPv4 helper + реальный UDP smoke для collab (free `cheapseek/beam-contributor`)

Причина: `docs/LOCATION_COOP_DESIGN.md` (целевой сценарий — LAN между двумя
машинами). Редактору нужен список LAN IPv4-адресов хоста для показа в
панели сессии; ядру `collab.rs` (T-285) нужен тест поверх реального
`platform_net::UdpSocket`, а не только `InMemoryNetwork`.

## Ограничения
- Файл (только он): `3tone/rust/src/platform_net.rs` (тесты в модуле).
  Без `lib.rs`, `collab.rs`, `main.rs`, `examples/editor`, docs, git.
- `unsafe` — только внутри допустимых FFI-блоков `platform_net.rs`
  (файл `platform_*.rs`), с проверкой границ/ошибок, без паник через FFI.
- Zero-deps, MSRV 1.70; production без `unwrap/expect/panic/TODO/new allow`.

## Задача
1. **`pub fn local_ipv4_addresses() -> Result<Vec<Ipv4Addr>, NetError>`**
   (имя/сигнатура на ваше усмотрение, задокументировать):
   - вернуть детерминированный (отсортированный, без дублей) список
     не-loopback IPv4-адресов активных интерфейсов машины для показа
     «подключитесь к 192.168.x.x:47800» в LAN;
   - Windows: Winsock/`GetAdaptersAddresses` (или `gethostname` +
     `getaddrinfo`/`gethostbyname`) через существующие FFI-паттерны
     `platform_net.rs`; при ошибке/отсутствии сети — `Ok(empty)` или
     typed `NetError` (не паника, не зависание, лимит буфера/адаптеров);
     учитывать loopback/APIPA/duplicate; на не-Windows — безопасный
     fallback (loopback или пустой список, документировано);
   - тесты: вызов не паникует, результат отсортирован/дедуплицирован, все
     адреса — IPv4, при наличии LAN-адреса он не loopback; не требовать
     конкретного IP в CI.
2. **Реальный UDP-транспорт для collab**:
   - использовать существующий `UdpSocket::bind`/`NetTransport`; убедиться,
     что bind `0.0.0.0:0`/`127.0.0.1:0`, send/recv и `local_addr` работают
     для двух сокетов на localhost (уже есть в platform_net, но проверить
     в связке с `collab`);
   - добавить интеграционный тест в `platform_net.rs` (cfg(test)):
     `InMemoryNetwork`-независимый сценарий `crate::collab::CollabHost` +
     `CollabClient` поверх двух `UdpSocket` на `127.0.0.1` ephemeral-портах:
     join → Welcome snapshot → Edit → Commit, ревизия/документ совпали;
     bounded poll-цикл (без бесконечных sleep/Instant-зависимых assert,
     без флейков; при недоступности UDP в окружении — корректный skip/иллюстрация?
     лучше реальный тест, UDP loopback на Windows доступен);
     проверить, что `local_ipv4_addresses()` не ломает тест.
   - если для теста нужен простой `CollabDocument` — определить локально в
     `#[cfg(test)]` (не трогать `collab.rs`).
3. **Проверки**: `cargo test --lib platform_net::`, `cargo test --lib
   collab::`, `cargo check`, `cargo clippy --all-targets -- -D warnings`
   (в platform_net.rs 0 ошибок; внешние игнорируй/сообщи), `cargo
   +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`, rustfmt. Отчёт по
   Agents.md; без мусора/отчётов в репозитории.
