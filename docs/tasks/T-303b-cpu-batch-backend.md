# T-303b — GA-BACKEND-009: пакетный/параллельный CPU-бекенд (free `opencode/deepseek-v4.1-flash-free`)

Причина: `docs/GA_BACKEND_STATUS.md` и T-303a: CPU-путь — скалярный
интерпретатор; для реального практического использования нужен
детерминированный батч/параллельный режим на CPU (без unsafe, zero-deps),
чтобы обрабатывать много независимых прогонов/семплов и подготовить почву
для настоящего SIMD/GPU parity. GPU-драйвер (T-304) отдельно.

## Ограничения
- Файлы (только они): `3tone/rust/src/ga_backend/runtime.rs`,
  `3tone/rust/src/ga_backend/backend/cpu_simd.rs`,
  `3tone/rust/src/ga_backend/registry.rs`,
  `3tone/rust/src/ga_backend/mod.rs` (только аддитивные API/реэкспорты).
  Без lib.rs/main.rs/ir/lower/ogon_bridge/прочих файлов/docs/git.
- Zero-deps, safe Rust (без `std::arch` intrinsics/unsafe), MSRV 1.70;
  production без `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. **Батч-исполнение CPU** в `runtime.rs` (и/или `cpu_simd.rs`):
   - `execute_module_batch(module: &Module, entry: &str, inputs_batch:
     &[&[f32]]) -> Result<Vec<ExecutionResult>, RuntimeError>` (или
     владеемые срезы/эквивалент): валидирует модуль/entry один раз,
     выполняет независимые наборы входов; результаты в исходном порядке
     (детерминизм); ошибка любого элемента возвращает типизированную
     `RuntimeError` (задокументировать: первый по индексу/все ошибки —
     выбрать и протестировать); пустой batch → Ok(empty).
   - `execute_module_batch_parallel(module, entry, inputs_batch,
     workers: usize) -> ...`: безопасный параллелизм через
     `std::thread::scope` (MSRV 1.70) с ограничением workers (например
     1..=64, clamp/ошибка), детерминированный порядок результатов,
     независимые копии values/slots; для малых batch/1 worker — без
     создания лишних потоков; без гонок/unsafe; ошибки детерминированно
     (первый индекс).
   - Публичные типы/константы лимитов batch (например MAX_BATCH_ITEMS=4096,
     MAX_BATCH_WORKERS=64) с проверкой границ; пустой/огромный batch →
     typed `RuntimeError::LimitExceeded`/подобное.
   - Не менять существующие `execute_module`/`execute_bytecode`/
     `CpuRuntime`/`GpuRuntime` контракты и результаты.
2. **CPU backend/registry**:
   - `CpuSimdBackend`: аддитивный метод/функция batch compile/execute
     (например `compile_and_run_cpu_batch`/`run_cpu_batch` в registry):
     lowering/emit `3TBC` один раз (или валидация), затем batch-исполнение
     байткода/IR; результаты должны совпадать с `execute_module` для
     каждого элемента; если bytecode интерпретатор не поддерживает batch
     напрямую — выполнять через decode/execute в батче, документировать.
   - `BackendCapabilities`/descriptor: обновить честные поля (например
     `supports_batch=true`, `uses_simd=false` — не обещать SIMD без
     реальной векторизации; если добавишь документированный параллельный
     режим — укажи `parallel_threads=true`), не ломать существующие
     поля/тесты (аддитивно или обнови тесты).
   - `backend_status_summary` при необходимости отразить batch/parallel
     поддержку (RU/EN).
3. **Тесты (детерминированные, без `Instant` в assert'ах)**:
   - batch == последовательные `execute_module` для 0/1/нескольких
     входов, включая GA+scalar модуль и ошибки (NonFinite/ArityMismatch/
     UnknownFunction/DivisionByZero) — одинаковые ошибки/порядок;
   - параллельный batch с workers=1/2/4/8 даёт побайтово те же результаты
     и порядок; пустой batch; workers=0/>MAX → typed ошибка/clamp согласно
     контракту; MAX_BATCH_ITEMS+1 → ошибка; большой разумный batch (например
     200–500 элементов) считается детерминированно и не слишком долго;
   - benchmark-smoke без `Instant` (детерминированный checksum/повтор);
   - существующие 70 тестов `ga_backend::` (или актуальное число) не ломать;
     rustdoc/MSRV/rustfmt.
4. Проверки: `cargo test --lib ga_backend::`, `cargo check`,
   `cargo clippy --all-targets -- -D warnings` (0 ошибок в ваших файлах;
   внешние игнорируй/сообщи; параллельно другие агенты правят иные
   модули), `cargo +1.70.0-x86_64-pc-windows-gnu check --all-targets`,
   `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md; без мусора/отчётов
   в repo.
