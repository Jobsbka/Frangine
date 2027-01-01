# T-299e — LIMITS-CORE: execution/factory/assets/baking (free `cheapseek/beam-contributor`)

Причина: `docs/LIMITS_AUDIT.md` §3/§6/§4: дефолтные лимиты графа/исполнения
и фабрики, число монтируемых паков и параметры bake-конфига тесноваты для
крупных проектов.

## Ограничения
- Файлы (только они): `3tone/rust/src/execution.rs`,
  `3tone/rust/src/factory.rs`, `3tone/rust/src/assets.rs`,
  `3tone/rust/src/baking.rs` (без lib.rs/main/examples/прочих файлов/docs/
  git; другие агенты правят editor/ga_backend/scenario/platform_cuda/audio/
  render).
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. `execution.rs`: `DEFAULT_MAX_GRAPH_NODES` 4096 → 16_384;
   `DEFAULT_MAX_GRAPH_CONNECTIONS` 16_384 → 65_536;
   `DEFAULT_MAX_OUTPUT_VALUES` 65_536 → 262_144; жёсткие
   `MAX_*_LIMIT` (1M/4M/16M), бюджеты kernel/wall, шаги/воркеры —
   safety-контроль не ослаблять.
2. `factory.rs`: `MAX_NAME_LEN` 256 → 512; `MAX_PORTS_PER_SIDE`
   128 → 256; `MAX_PARAMETERS` 128 → 256; `MAX_FACTORY_DEFINITIONS`
   4096 → 16_384.
3. `assets.rs`: `MAX_MOUNTED_PACKS` 64 → 256; `MAX_ASSET_BYTES` 512 MiB
   не менять (safety), производные лимиты mesh не ослаблять.
4. `baking.rs`: `MAX_BAKE_ENTRIES` 4096 → 16_384;
   `MAX_BAKE_NAME_BYTES` 1024 → 4096; байтовые safety-лимиты
   (`MAX_BAKE_SOURCE_BYTES`/`TOTAL_BYTES`/`CONFIG_BYTES`) не ослаблять.
5. Тесты: обновить старые граничные тесты символически/под новые
   константы; добавить проверки новых границ (ровно max/max+1, typed
   ошибки/limit) без гигантских аллокаций/долгих циклов; проверить, что
   дефолты исполнения/фабрики/паков/bake-конфига работают; существующие
   функциональные/детерминизм-тесты не ломать; benchmark-smoke без
   `Instant`.
6. Проверки: `cargo test --lib execution::`, `factory::`, `assets::`,
   `baking::`, `cargo check`, `cargo clippy --all-targets -- -D warnings`
   (0 ошибок в ваших файлах; внешние игнорируй/сообщи),
   `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без мусора/отчётов
   в repo.
