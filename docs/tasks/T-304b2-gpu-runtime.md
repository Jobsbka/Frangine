# T-304b2 — GA GPU: реальный GpuRuntime/batch через CUDA + parity с CPU (free `opencode/deepseek-v4.1-flash-free`)

Причина: T-304a дал рабочий `platform_cuda.rs` (проверено на RTX 3060:
`add_one` PTX kernel, драйвер 13030, sm_86), T-304b1 — валидный PTX
kernel ABI (`nvptx.rs`: `.visible .entry` с `p_in/p_out/p_slots/p_n`,
`%ctaid/%ntid/%tid`, ret/store). Осталось соединить: GPU runtime,
реестр/`Auto`, parity с CPU и типизированные ошибки; CLI `run-ga --gpu`
— следующим шагом T-304b3.

## Ограничения
- Файлы (только они): `3tone/rust/src/ga_backend/runtime.rs`,
  `3tone/rust/src/ga_backend/backend/nvptx.rs` (только аддитивный helper
  имени entry/расчёт metadata, если нужно), `3tone/rust/src/ga_backend/
  backend/mod.rs`, `3tone/rust/src/ga_backend/registry.rs`,
  `3tone/rust/src/ga_backend/mod.rs`,
  `3tone/rust/src/platform_cuda.rs` (только аддитивные API при
  необходимости; без поломки 8 существующих тестов). Без lib.rs/main.rs/
  examples/docs/git; другие агенты правят editor/collab/scenario/morph/
  shader/platform_net.
- Zero-deps, safe Rust (unsafe только уже существующий FFI в
  platform_cuda.rs), MSRV 1.70; production без
  `unwrap/expect/panic/TODO/new allow/unsafe`.

## Задача
1. **GPU runtime (`runtime.rs`)**:
   - `execute_module_gpu_batch(module: &Module, entry: &str,
     inputs_batch: &[&[f32]]) -> Result<Vec<f32>, RuntimeError>` (или
     эквивалент, задокументировать; для каждого входа — результат `ret`
     или 0.0 при `ret=None`, как в PTX ABI):
     * валидация/ lowering (`lower_ga_ops`) один раз; `emit_ptx` из
       `nvptx.rs`; имя entry-функции через helper (учитывать санитизацию
       имён T-304b1); ошибки lowering/emit → типизированные;
     * проверка batch: 0..=MAX_BATCH_ITEMS (пустой batch → пустой
       результат после валидации module/entry; > лимита → `LimitExceeded`);
       арность входов = params.len() (иначе `ArityMismatch`); каждое
       значение finite/NaN-политика как CPU (`NonFinite`);
     * через `platform_cuda`: `cuda_probe`/`CudaContext` (device 0),
       `CudaModule::load_ptx`, `CudaFunction::find`, `CudaBuffer`:
       `p_in` layout `[n][param_count]` f32, `p_out` `[n]`, `p_slots`
       `[n][slot_count]` f32 (slot_count = max slot+1 или 1; если слотов
       нет — валидный фиктивный buffer, ядро его не трогает),
       `CudaArg::DevicePtr(&in/out/slots)` + `U32(n)`; grid =
       `(ceil(n/256).max(1),1,1)`, block `(256,1,1)` (или безопасный
       выбор для малых n); launch+sync (API уже sync); copy out;
       проверить финитность результатов (`NonFinite`);
     * ошибки CUDA → типизированные `RuntimeError` (добавить аддитивные
       варианты при необходимости: DriverUnavailable только для
       отсутствия GPU/драйвера; GpuCompile/GpuLaunch/GpuSync/
       GpuOutOfMemory/Driver и т.п.), RU/EN локализация как у остальных;
       без паник/утечек (RAII CudaBuffer/Module/Context).
   - `GpuRuntime::execute` (одиночный вход) использует тот же путь;
     `GpuRuntime::name()` остаётся "gpu"; если GPU/драйвер недоступен —
     `RuntimeError::DriverUnavailable` (без фейкового результата).
   - CPU-функции (`execute_module`, `execute_module_batch*`,
     `CpuRuntime`, bytecode) не ломать.
2. **Registry/`Auto`**:
   - определить доступность NVPTX через `platform_cuda` (probe/cached;
     device name/CC/драйвер);
   - `BackendDescriptor`/`BackendCapabilities`: Nvptx `available=true` при
     наличии CUDA-устройства (имя устройства/драйвер в описании/статусе),
     иначе false с typed `DriverUnavailable`; `uses_simd=false` CPU
     остаётся; `BackendRequest::Auto` при наличии GPU выбирает Nvptx,
     иначе CPU (fallback); `select_backend(Nvptx)` → ошибка
     `DriverUnavailable` без GPU (типизированно, без паники);
   - `compile_and_run_gpu_batch`/`run_with_backend` для Nvptx реально
     исполняют (а не ArtifactOnly); CPU ветка `run_with_backend` как
     раньше; `compile_and_run_cpu*` без изменений;
   - `backend_status_summary` RU/EN показывает реальный статус GPU/CPU;
     обновить существующие тесты registry под Auto-приоритет GPU при
     наличии и добавить проверки fallback/отказа.
3. **Тесты (на этой машине реально с RTX 3060; skip только если
   `cuda_probe()==Err(NotAvailable)`)**:
   - scalar kernel: `a+b`, `a*b+c`, `FSqrt`/`FDiv` (finite) — GPU == CPU
     bit-exact/в допуске; batch 1/32/512–2048 входов, порядок/значения
     совпадают с CPU; детерминированный повтор;
   - GA-модули (GeomMul/Sandwich/Exp) после lowering: GPU vs CPU parity
     в разумном допуске (sin/cos approx; документировать допуск;
     арифметика exact); `ret=None` → 0.0; `Load/Store` slots работают
     (если слоты есть в IR); несколько функций/entry выбор;
   - ошибки: пустой/битый module, неизвестный entry, неверная арность,
     >MAX_BATCH_ITEMS, nonfinite вход/результат, невалидный PTX/драйвер
     (где достижимо) — типизированы, без паник/утечек;
   - registry: Auto→GPU при устройстве, Cpu принудительно, Nvptx
     реально исполняет; status summary содержит RTX 3060/драйвер; при
     отсутствии GPU (эмуляция/ветка) — DriverUnavailable/CPU fallback;
   - существующие 94 test `ga_backend::`, 8 `platform_cuda::` проходят;
     benchmark-smoke без `Instant`; детерминизм.
4. Проверки: `cargo test --lib ga_backend::`, `platform_cuda::`,
   `cargo check`, `cargo clippy --all-targets -- -D warnings` (0 ошибок в
   ваших файлах; внешние игнорируй/сообщи; параллельно T-294b/T-289/
   T-307 правят другие файлы), `cargo +1.70.0-x86_64-pc-windows-gnu check
   --all-targets`, `cargo doc --no-deps`, rustfmt. Отчёт по Agents.md с
   фактическими результатами/числом тестов/доказательством GPU; без
   мусора/отчётов в repo.
