# T-303a — GA-BACKEND-008: реестр/выбор бекендов и CPU compile-run фасад (free `opencode/deepseek-v4.1-flash-free`)

Причина: `docs/GA_BACKEND_STATUS.md`: у GA-backend пока нет реестра/выбора
бекендов и fallback-цепочки; CPU-путь (bytecode+runtime) есть, NVPTX —
эмиттер PTX без драйвера. Нужен единый façade для выбора бекенда и
детерминированный каталог возможностей (без фейкового GPU), чтобы затем
CLI/редактор/граф могли выбирать backend.

## Ограничения
- Файлы (только они): новый `3tone/rust/src/ga_backend/registry.rs`,
  `3tone/rust/src/ga_backend/mod.rs` (только `pub mod registry;` +
  реэкспорты), тесты в registry.rs. Без lib.rs/main.rs/ir/lower/runtime/
  backend/*/ogon_bridge/прочих файлов/docs/git. Другие агенты правят
  collab/location_ops/editor/audio/render/shader — не пересекается.
- Zero-deps, safe Rust, MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. В `ga_backend/registry.rs`:
   - `BackendId { CpuSimd, Nvptx }` (или `Cpu`/`Nvptx` — не ломать
     существующие имена `CpuSimdBackend`/`NvptxBackend`);
   - `BackendRequest { Auto, Cpu, Nvptx }` (или эквивалент);
   - `BackendDescriptor { id, canonical_name, available: bool,
     unavailable_reason: Option<BackendError/string>, capabilities? }` —
     для `CpuSimd`: available=true (bytecode+runtime, честно указать
     «safe bytecode, scalar interpreter», не обещать SIMD); для `Nvptx`:
     available=false с typed `DriverUnavailable`/причиной (эмиттер PTX
     есть, исполнения без драйвера нет);
   - `backend_catalog() -> Vec<BackendDescriptor>` детерминированный
     (порядок CPU, Nvptx), RU/EN локализованные имена/описания через
     `ga_backend_aliases`/`localized` (аддитивно, не ломать API);
   - `ApiVersion`/`select_backend(request) -> Result<Box<dyn Backend>,
     BackendError>` или enum-обёртка `SelectedBackend`:
     * `Auto` → CPU (единственный доступный), `Cpu` → CpuSimdBackend,
     * `Nvptx`/`Gpu` → typed `BackendError::DriverUnavailable` (если
       такого варианта в enum ещё нет — не менять enum? тогда вернуть
       `BackendError::Unsupported...`? Лучше проверить: `ga_backend`
       `runtime::RuntimeError::DriverUnavailable` уже есть; в registry
       можно определить свой `RegistryError` с `DriverUnavailable`,
       либо использовать `RuntimeError`; не ломать существующие ошибки);
   - `compile_and_run_cpu(module: &Module, entry: &str, inputs: &[f32])
     -> Result<ExecutionResult/RuntimeError...>`: аккуратный фасад:
     lowering → `CpuSimdBackend::emit` (байткод `3TBC`) → decode/execute
     (`execute_bytecode`/`execute_module`), с проверкой, что CPU-путь
     реально использует bytecode (или задокументировать, если
     `execute_module` идёт напрямую IR; главное — единый вызов и
     корректный результат/типизированные ошибки); `run_with_backend`
     для выбранного `BackendId` (Nvptx только `emit` PTX без запуска);
   - `backend_status_summary(locale) -> String` для CLI/UI/документации
     (детерминированная строка со списком).
2. Тесты (без `Instant`): каталог/порядок/локализация RU/EN; выбор
   Auto/Cpu/Nvptx; Nvptx возвращает typed отказ об отсутствии драйвера
   (без паники); `compile_and_run_cpu` на простом модуле с GA+scalar
   (совпадает с `execute_module`/числовым оракулом), ошибки entry/входов/
   lowering типизированы; emit CPU bytecode начинается с `3TBC`;
   Nvptx emit PTX содержит `.version 8.0`; детерминизм; benchmark-smoke
   без `Instant`; существующие `ga_backend::` тесты не ломать.
3. Проверки: `cargo test --lib ga_backend::`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние игнорируй/сообщи; параллельно другие агенты правят иные
   модули), `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без мусора/отчётов
   в repo.
