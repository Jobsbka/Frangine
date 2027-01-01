# 3Tone — статус проприетарного GA-мультибекенда

Дата: 01.01.2027 21:00 GMT+3. Контур: `3tone/rust/src/ga_backend/**`,
`ga_clifford.rs`, `ga_backend_aliases.rs`, `ogon_graph.rs`/`main.rs` CLI.

## Что уже есть (принято/протестировано)

- **Собственный GA IR** (`ga_backend/ir.rs`): `Signature`/`GaType`/
  `BladeMask`/`Value`/`Inst`/`Function`/`Module`, `Cl(p,q,r)` до 6D (≤64
  блейдов), GA-инструкции `GeomMul`, `Sandwich`, `Exp` + скалярные
  `Const/FAdd/FMul/FDiv/FSqrt/FSin/FCos/Load/Store`, валидация/лимиты/
  типизированные ошибки (10 тестов).
- **Lowering** (`lower.rs`): GA → скалярный SSA; проекция GA-значений в
  смешанных scalar-инструкциях/`ret` на blade 0; `EXP_TERMS=12` + guard
  больших аргументов; транзакционность ошибок (8 тестов).
- **Clifford-ядро** (`ga_clifford.rs`): таблицы произведения, reverse/
  grade/norm, разреженное произведение, sandwich, exp бивектора,
  корректная семантика null-векторов PGA3D (17 тестов).
- **OGON-мост IR** (`ga_backend/ogon_bridge.rs`): `Module ↔ OgonDocument`
  (узлы `@Module/@Function/@Inst/@Signature/@GaType`, гиперрёбра SSA/
  param/ret, точные hex-маски/float), канонический порядок, валидация,
  round-trip, RU/EN алиасы `op` (20 тестов).
- **RU/EN alias-слой** (`ga_backend_aliases.rs`): термины/ошибки/подписи,
  RU default, EN через `BackendLocale::En` (17 тестов).
- **CPU-путь (эталон/fallback)**: `CpuSimdBackend` выдаёт компактный
  детерминированный байткод `3TBC` v1; `runtime.rs` исполняет IR/байткод
  на CPU с guards (`InvalidValue`, `NonFinite`, деление на 0, лимиты);
  добавлены детерминированные batch/parallel режимы
  (`execute_module_batch[_parallel]`, `compile_and_run_cpu_batch[_parallel]`
  через `std::thread::scope`, `uses_simd=false` — честно, без заявки на
  intrinsics); реестр/выбор бекендов (`registry.rs`: CPU/NVPTX, `Auto`
  → CPU), typed `DriverUnavailable` для NVPTX до реального драйвера.
- **CLI**: `inspect-ga <module.ogon>` (сводка), `run-ga <module.ogon>
  [--entry] [--gpu] [inputs...]` — CPU-исполнение через
  `ogon_to_module -> lower_ga_ops -> CpuRuntime`; `--gpu` возвращает
  typed `DriverUnavailable` (без фейкового исполнения); 4 CLI-теста.
- **Итог тестов**: `ga_backend::` ~59, `ga_clifford::` 17,
  `ga_backend_aliases::` 17, `collab::` 35, `location_ops::` 31; rustfmt/
  MSRV/rustdoc зелёные; production без unsafe/unwrap/TODO.

## Честные ограничения на сейчас

1. **GPU-бекенд — только эмиттер PTX, не исполнение.**
   `NvptxBackend` детерминированно генерирует PTX 8.0 text (`sm_80`) для
   скалярного lowered IR (`.func`, fadd/mul/div/sqrt/sin/cos/ld/st), но:
   - нет реального драйвера (`GpuRuntime::execute` всегда
     `DriverUnavailable`);
   - нет `platform_cuda.rs`/`platform_vulkan.rs` FFI, загрузки/компиляции
     PTX, выделения буферов, launch-обёртки (`.entry`/`%tid`/grid/block),
     копирования результатов, обработки ошибок драйвера;
   - PTX не валидируется `ptxas` и не исполняется на GPU — parity-тестов
     CPU↔GPU нет (только детерминизм текста/структуры).
2. **`CpuSimdBackend` — safe bytecode/interpreter + batch/parallel
   fallback, но не SIMD.** Имя историческое: `3TBC` байткод + скалярный
   интерпретатор; есть детерминированный батч/потоки (T-303b), но нет
   настоящих AVX2/SSE/NEON/батч-по-блейдам kernels/тайлинга; `uses_simd`
   честно `false`. Это эталон/fallback для GPU-пути, не цель.
3. **Узкий IR/язык**:
   - `ret` только скалярный (f32); многоблейдовый возврат не
     представляется — GA-результат проецируется на blade 0;
   - нет общих multivector add/sub/scale/reverse/grade/dual/meet/join,
     произвольного sandwich, ветвлений/циклов/массивов/вызовов функций,
     пользовательских структур; `Exp` — Taylor с guard, без полного
     range reduction для средних больших аргументов;
   - нет символических/оптимизационных проходов, CSE, планировщика,
     autotune.
4. **Нет реестра/выбора бекендов**: trait `Backend` простой (`name/emit`),
   нет fallback-цепочки `auto → cpu_simd → scalar`, CLI `--backend`,
   кэша скомпилированных модулей, профилирования; CLI умеет только CPU
   или `--gpu` (отказ).
5. **Нет второго GPU-вендора**: AMDGPU/HSA (`/dev/kfd`/HIP) backend ещё
   не реализован. SPIR-V/Vulkan/Metal/DXIL/OpenCL не являются целью
   (нативный GA-мультибекенд работает напрямую с вендорскими
   нотациями/драйверами: NVPTX/CUDA, AMD GPU ISA/HSA).
6. **Нет интеграции в граф/DSL/редактор**: GA-backend доступен как
   библиотека/CLI/OGON-файлы; узлы графа/DSL/редактор его пока не
   вызывают (T-046/T-098/T-099 впереди). GPU Motor/DQ palette (T-076)
   тоже отдельно.

## Очередь развития (после LAN-фундамента/лимитов)

- **T-303 (P1)**: настоящий CPU SIMD/параллельный backend (безопасные
  батч-ядра/авто-векторизация, детерминированные редукции, benchmark
  против текущего интерпретатора), реестр бекендов + fallback
  (`auto/cpu/bytecode`), CLI `--backend`; расширение IR: multi-blade
  return/linear ops, reverse/grade/general sandwich, массивы/память,
  ветвления; parity-тесты с оракулами `ga_clifford`.
- **T-304 (P1)**: реальный GPU-драйвер через `platform_*.rs` (raw FFI
  `nvcuda.dll`/CUDA Driver API или Vulkan compute, zero-deps без SDK):
  компиляция/загрузка PTX/SPIR-V, буферы, launch, ошибки, typed
  `DriverUnavailable` как fallback; тесты GPU↔CPU parity (опционально
  skip без драйвера), PTX `.entry`/kernel wrapper, проверка
  `ptxas` при наличии.
- **T-305 (P2)**: GPU-native развитие без Vulkan/SPIR-V (решение
  владельца 01.01.2027: нативный мультибекенд самодостаточен; вендорские
  нотации/код — NVIDIA NVPTX/CUDA, AMD AMDGPU/HSA — это и есть аналог
  SPIR-V/Vulkan, только занативленный под GA): AMDGPU/HSA backend
  (`/dev/kfd`/HIP-путь), autotune/кэш/профилирование, вендорские
  оптимизации кодогенерации, GPU Motor/DQ palette (T-076), интеграция с
  узлами/DSL/редактором, символические оптимизации. SPIR-V/Vulkan/Metal/
  DXIL/OpenCL в ближайший план не входят.

Вывод: **проприетарный фундамент (IR/lowering/Clifford/OGON/алиасы/CPU
runtime/CLI) готов и проверен; реальный GPU-путь и настоящий SIMD — ещё
не реализованы, сейчас это честный typed-контракт и PTX-эмиттер без
драйвера.** Фейкового GPU/«магии» нет.
